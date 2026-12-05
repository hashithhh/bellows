"""Contract tests for src/bellows/server.py (spec: docs/specs/server.md).

A real uvicorn server on a free loopback port, driven by an httpx client: in-process ASGI
transports buffer the whole body and would hide streaming bugs.
"""

import json
import socket
import threading
import time
from contextlib import contextmanager

import pytest
from support import require_module

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")
httpx = pytest.importorskip("httpx")
uvicorn = pytest.importorskip("uvicorn")
pytest.importorskip("fastapi")
qwen3 = require_module("bellows.model.qwen3")
engine_mod = require_module("bellows.engine")
server_mod = require_module("bellows.server")
from fakes import ByteCodec, IdCodec, ScriptedModel  # noqa: E402  (needs torch, imported above)

CODEC = ByteCodec()


@contextmanager
def serving(model, max_len=64, eos_ids=(), codec=CODEC):
    """Engine + app + uvicorn in a background thread; yields (base_url, engine)."""
    eng = engine_mod.Engine(model, max_len=max_len, eos_ids=eos_ids)
    eng.start()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(server_mod.create_app(eng, codec), log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started:
        assert time.monotonic() < deadline, "server did not start"
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}", eng
    finally:
        server.should_exit = True
        thread.join(15)
        eng.stop()
        sock.close()


def generate(base, body, timeout=30):
    """POST /generate. Returns (status, content-type, json-or-None, events)."""
    with httpx.Client(timeout=timeout) as client:
        with client.stream("POST", f"{base}/generate", json=body) as r:
            ctype = r.headers.get("content-type", "")
            if r.status_code != 200:
                return r.status_code, ctype, json.loads(r.read()), []
            events = []
            for line in r.iter_lines():
                if not line or line.startswith(":"):  # blank separators, SSE comments
                    continue
                assert line.startswith("data: "), line
                events.append(json.loads(line[len("data: ") :]))
            return r.status_code, ctype, None, events


def split(events):
    """Token events, then exactly one final event, last."""
    *tokens, final = events
    assert final.get("done") is True, final
    assert all("done" not in e and set(e) == {"token_id", "text"} for e in tokens), tokens
    return tokens, final


@pytest.fixture(scope="module")
def lively(lively_checkpoint):
    return qwen3.load(lively_checkpoint, dtype=torch.float32)


def test_s1_stream_matches_oracle(lively, lively_cases):
    ids, expected = lively_cases[3]
    prompt = IdCodec().decode(ids)  # the server must hand the engine exactly these ids
    with serving(lively, codec=IdCodec()) as (base, _):
        status, ctype, _, events = generate(
            base, {"prompt": prompt, "max_new_tokens": 16, "ignore_eos": True}
        )
    assert status == 200 and ctype.startswith("text/event-stream")
    tokens, final = split(events)
    assert [e["token_id"] for e in tokens] == expected[:16]
    assert final["reason"] == "length" and final["num_tokens"] == 16
    assert final["prompt_token_ids"] == ids  # S6
    assert final["error"] is None
    t = final["timing"]
    assert t["t_submit"] <= t["t_first_token"] <= t["t_done"]


def test_s2_text_rule():
    # "𝔘" is 4 bytes, "é" 2, "東" 3: with ByteCodec each byte is a token, so every one of these
    # characters arrives split across tokens.
    target = "a𝔘é東z"
    script = CODEC.encode(target)
    with serving(ScriptedModel(prompt_len=2, script=script)) as (base, _):
        _, _, _, events = generate(
            base, {"prompt": "hi", "max_new_tokens": len(script), "ignore_eos": True}
        )
    tokens, final = split(events)
    assert [e["token_id"] for e in tokens] == script
    assert "".join(e["text"] for e in tokens) + final["text"] == CODEC.decode(script) == target
    assert not any("\ufffd" in e["text"] for e in tokens)
    assert final["text"] == ""


def test_s2_cut_mid_character():
    # The length limit stops after 2 of the 4 bytes of "𝔘": the remainder is U+FFFD and belongs
    # in the final event, not lost and not sent early.
    script = CODEC.encode("ok𝔘")
    with serving(ScriptedModel(prompt_len=2, script=script)) as (base, _):
        _, _, _, events = generate(base, {"prompt": "hi", "max_new_tokens": 4, "ignore_eos": True})
    tokens, final = split(events)
    assert "".join(e["text"] for e in tokens) == "ok"
    assert final["text"] == CODEC.decode(script[:4])[2:] == "\ufffd"


@pytest.mark.parametrize(
    "body,status",
    [
        ({"prompt": "hi", "max_new_tokens": 4, "temperature": 0.7}, 422),
        ({"prompt": "hi", "max_new_tokens": 4, "top_p": 0.9}, 422),
        ({"prompt": "hi", "max_new_tokens": 4, "seed": 1}, 422),
        ({"prompt": "hi", "max_new_tokens": 4, "foo": 1}, 422),
        ({"prompt": "hi"}, 422),
        ({"prompt": "hi", "max_new_tokens": 0}, 422),
        ({"prompt": "", "max_new_tokens": 4}, 422),
        ({"prompt": "x" * 60, "max_new_tokens": 8}, 400),
    ],
    ids=["temperature", "top_p", "seed", "unknown", "missing", "zero", "empty", "too-long"],
)
def test_s3_rejections(body, status):
    with serving(ScriptedModel(prompt_len=2, script=[3, 4, 5, 6])) as (base, eng):
        got, ctype, payload, events = generate(base, body)
        assert got == status
        assert not ctype.startswith("text/event-stream") and events == []
        assert payload is not None
        # The engine is still fine afterwards.
        ok, _, _, events = generate(base, {"prompt": "hi", "max_new_tokens": 2})
        assert ok == 200 and split(events)[1]["reason"] == "length"


def test_s4_health_while_streaming():
    # The engine is held at step 3 until /health has answered. A server whose event loop waits on
    # the engine cannot answer while it is held, so the request times out and the test fails. No
    # wall-clock threshold: a slow CI runner only makes a passing run slower.
    gate = threading.Event()
    gated = ScriptedModel(prompt_len=2, script=list(range(10, 20)), gate=gate, gate_at=3)
    with serving(gated) as (base, _):
        first_token = threading.Event()
        result = {}

        def stream():
            with httpx.Client(timeout=60) as client:
                body = {"prompt": "hi", "max_new_tokens": 10, "ignore_eos": True}
                with client.stream("POST", f"{base}/generate", json=body) as r:
                    lines = []
                    for line in r.iter_lines():
                        if line.startswith("data: "):
                            lines.append(line)
                            first_token.set()
                    result["lines"] = lines

        t = threading.Thread(target=stream)
        t.start()
        try:
            assert first_token.wait(15)
            r = httpx.get(f"{base}/health", timeout=10)
        finally:
            gate.set()  # bounded cleanup whether or not /health answered
            t.join(30)
    assert r.status_code == 200 and r.json() == {"status": "ok"}
    assert len(result["lines"]) == 11  # the stream itself was not disturbed


def test_s5_eos():
    script = [10, 11, 12, 99, 13, 14]
    with serving(ScriptedModel(prompt_len=2, script=script), eos_ids={99}) as (base, _):
        _, _, _, events = generate(base, {"prompt": "hi", "max_new_tokens": 6})
        tokens, final = split(events)
        assert [e["token_id"] for e in tokens] == [10, 11, 12, 99]
        assert final["reason"] == "eos" and final["num_tokens"] == 4
        _, _, _, events = generate(base, {"prompt": "hi", "max_new_tokens": 6, "ignore_eos": True})
        tokens, final = split(events)
        assert [e["token_id"] for e in tokens] == script and final["reason"] == "length"


def test_s7_error_mid_stream():
    failing = ScriptedModel(prompt_len=2, script=[3, 4, 5, 6], fail_at=2)
    with serving(failing) as (base, _):
        status, _, _, events = generate(base, {"prompt": "hi", "max_new_tokens": 4})
        assert status == 200
        tokens, final = split(events)
        assert [e["token_id"] for e in tokens] == [3, 4]
        assert final["reason"] == "error" and final["error"]
        _, _, _, events = generate(base, {"prompt": "hi", "max_new_tokens": 4})
        assert [e["token_id"] for e in split(events)[0]] == [3, 4, 5, 6]


def test_s8_health_after_stop():
    with serving(ScriptedModel(prompt_len=2, script=[3])) as (base, eng):
        assert httpx.get(f"{base}/health", timeout=5).status_code == 200
        eng.stop()
        assert httpx.get(f"{base}/health", timeout=5).status_code == 503
