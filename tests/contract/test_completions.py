"""Disconnects, the queue limit and POST /v1/completions, on the batch engine over real HTTP
(spec: docs/specs/server.md)."""

import json
import socket
import threading
import time
from contextlib import ExitStack, contextmanager

import pytest
from support import require_module

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")
httpx = pytest.importorskip("httpx")
uvicorn = pytest.importorskip("uvicorn")
pytest.importorskip("fastapi")
qwen3 = require_module("bellows.model.qwen3")
batch_mod = require_module("bellows.batch_engine")
allocator = require_module("bellows.kv.allocator")
server_mod = require_module("bellows.server")
from fakes import IdCodec  # noqa: E402  (needs torch, imported above)


@pytest.fixture(scope="module")
def lively(lively_checkpoint):
    return qwen3.load(lively_checkpoint, dtype=torch.float32)


@contextmanager
def serving(model, *, max_batch=2, eos_ids=(), delay=0.0, blocks=64, **app_kwargs):
    """A real server on the batch engine; `delay` slows each step so a test can act mid-stream."""
    with ExitStack() as cleanup:
        pool = allocator.KVPool(model.config, blocks, block_size=16, dtype=torch.float32,
                                device="cpu")
        eng = batch_mod.BatchEngine(model, max_len=256, eos_ids=eos_ids, kv_pool=pool,
                                    max_batch=max_batch)
        eng.on_step = (lambda _: time.sleep(delay)) if delay else None
        eng.start()
        cleanup.callback(eng.stop)
        sock = cleanup.enter_context(socket.socket())
        sock.bind(("127.0.0.1", 0))
        app = server_mod.create_app(eng, IdCodec(), **app_kwargs)
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        cleanup.callback(thread.join, 15)
        cleanup.callback(setattr, server, "should_exit", True)
        until(lambda: server.started)
        yield f"http://127.0.0.1:{sock.getsockname()[1]}", eng


def until(condition, timeout=10):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached in time"
        time.sleep(0.01)


def idle(eng):
    return not eng.scheduler.has_work() and eng.pool.allocator.num_free == 64


def body(ids, **extra):
    return {"prompt": IdCodec().decode(ids), "max_new_tokens": 200, "ignore_eos": True, **extra}


def test_d1_closing_a_stream_frees_its_seat_and_memory(lively, lively_cases):
    with serving(lively, delay=0.02) as (base, eng):
        with httpx.Client(timeout=30) as client:
            with client.stream("POST", f"{base}/generate", json=body(lively_cases[0][0])) as r:
                next(r.iter_lines())
                assert eng.pool.allocator.num_free < 64
        until(lambda: idle(eng))
        assert eng.stats["steps"] < 150, "the engine wrote the whole answer for nobody"


def test_d2_closing_a_waiting_request_removes_it_from_the_queue(lively, lively_cases):
    with serving(lively, max_batch=1, delay=0.02) as (base, eng):
        with httpx.Client(timeout=30) as client:
            with client.stream("POST", f"{base}/generate", json=body(lively_cases[0][0])) as r:
                next(r.iter_lines())
                with pytest.raises(httpx.ReadTimeout):
                    httpx.post(f"{base}/v1/completions", timeout=0.3, json={
                        "prompt": IdCodec().decode(lively_cases[1][0]), "max_tokens": 200})
                until(lambda: eng.queue_depth() == 0)
                assert len(eng.scheduler.running) == 1, "the other stream must keep running"


def test_d3_the_survivor_of_a_cancel_still_matches_the_oracle(lively, lively_cases):
    (ids_a, _), (ids_b, expected) = lively_cases[0], lively_cases[3]
    pool = allocator.KVPool(lively.config, 64, block_size=16, dtype=torch.float32, device="cpu")
    eng = batch_mod.BatchEngine(lively, max_len=256, eos_ids=(), kv_pool=pool)
    eng.start()
    try:
        a = eng.submit(ids_a, 200, ignore_eos=True)
        b = eng.submit(ids_b, len(expected), ignore_eos=True)
        a.events.get(timeout=30)
        eng.cancel(a)
        eng.cancel(a)  # a second call does nothing
        got = [b.events.get(timeout=30).token_id for _ in expected]
        assert got == list(expected)
        events = []
        while not events or not hasattr(events[-1], "reason"):
            events.append(a.events.get(timeout=30))
        assert events[-1].reason == "cancelled" and len(events) < 200
        until(lambda: idle(eng))
        assert a.events.empty()
    finally:
        eng.stop()
    eng.cancel(b)  # after the end and after stop: no error


def test_q1_a_full_queue_answers_429(lively, lively_cases):
    ids = lively_cases[0][0]
    with serving(lively, max_batch=1, delay=0.02, max_waiting=1) as (base, eng):
        with httpx.Client(timeout=30) as client:
            with client.stream("POST", f"{base}/generate", json=body(ids)) as r:
                next(r.iter_lines())
                eng.submit(ids, 4)
                until(lambda: eng.queue_depth() == 1)
                for path, extra in (("/generate", body(ids)),
                                    ("/v1/completions", {"prompt": IdCodec().decode(ids)})):
                    refused = httpx.post(f"{base}{path}", json=extra)
                    assert refused.status_code == 429 and refused.headers["retry-after"] == "1"
        until(lambda: idle(eng))
        assert httpx.post(f"{base}/generate", json=body(ids)).status_code == 200


def test_o1_completion_matches_the_oracle(lively, lively_cases):
    ids, expected = lively_cases[3]
    with serving(lively, model_name="tiny") as (base, _):
        r = httpx.post(f"{base}/v1/completions", timeout=30, json={
            "model": "tiny", "prompt": IdCodec().decode(ids), "max_tokens": 16, "temperature": 0})
        models = httpx.get(f"{base}/v1/models").json()
    out = r.json()
    assert r.status_code == 200 and out["object"] == "text_completion" and out["model"] == "tiny"
    (choice,) = out["choices"]
    assert choice["text"] == IdCodec().decode(expected[:16])
    assert choice["finish_reason"] == "length" and choice["index"] == 0
    assert out["usage"] == {"prompt_tokens": len(ids), "completion_tokens": 16,
                            "total_tokens": len(ids) + 16}
    assert [m["id"] for m in models["data"]] == ["tiny"]


def test_o2_streamed_pieces_join_to_the_same_text_and_end_with_done(lively, lively_cases):
    ids, expected = lively_cases[3]
    with serving(lively) as (base, _):
        text = httpx.post(f"{base}/v1/completions", timeout=30, json={
            "prompt": IdCodec().decode(ids), "max_tokens": 16, "stream": True}).text
    lines = [line[6:] for line in text.splitlines() if line]
    assert lines[-1] == "[DONE]"
    chunks = [json.loads(line)["choices"][0] for line in lines[:-1]]
    assert "".join(c["text"] for c in chunks) == IdCodec().decode(expected[:16])
    assert [c["finish_reason"] for c in chunks[:-1]] == [None] * (len(chunks) - 1)
    assert chunks[-1]["finish_reason"] == "length"


@pytest.mark.parametrize("stream", [False, True])
def test_o3_the_end_token_stops_the_answer_and_is_not_shown(lively, lively_cases, stream):
    ids, expected = lively_cases[3]
    end = expected[5]
    kept = expected[:expected.index(end)]
    with serving(lively, eos_ids={end}) as (base, _):
        r = httpx.post(f"{base}/v1/completions", timeout=30, json={
            "prompt": IdCodec().decode(ids), "max_tokens": 16, "stream": stream})
    if stream:
        chunks = [json.loads(line[6:])["choices"][0] for line in r.text.splitlines()
                  if line and line != "data: [DONE]"]
        text, reason = "".join(c["text"] for c in chunks), chunks[-1]["finish_reason"]
    else:
        text, reason = r.json()["choices"][0]["text"], r.json()["choices"][0]["finish_reason"]
    assert text == IdCodec().decode(kept) and reason == "stop"


@pytest.mark.parametrize("extra, status", [
    ({"temperature": 0.7}, 422), ({"n": 2}, 422), ({"top_p": 0.9}, 422), ({"max_tokens": 0}, 422),
    ({"prompt": ""}, 422), ({"max_tokens": 5000}, 400)])
def test_o4_what_it_cannot_do_is_refused(lively, extra, status):
    with serving(lively) as (base, _):
        r = httpx.post(f"{base}/v1/completions", json={"prompt": " 5 6 7", **extra})
    assert r.status_code == status
