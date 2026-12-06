"""CPU tests of the B1 GPU driver's plumbing (scripts/b1_gpu.py): E's responses are recorded byte
for byte, replayed byte for byte, and judged with stored scores through the real harness.

The party entry points need the owner modules and a GPU; they are exercised by the run itself.
"""

import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import harness
import pytest

from scripts import b1_gpu as gpu

pytest.importorskip("httpx")

V = 8


def frame(event):
    return b"data: " + json.dumps(event).encode() + b"\n\n"


def body(tokens, prompt_ids, reason="length"):
    events = b"".join(frame({"token_id": t, "text": ""}) for t in tokens)
    final = {"done": True, "reason": reason, "num_tokens": len(tokens), "text": "",
             "prompt_token_ids": prompt_ids, "error": None,
             "timing": {"t_submit": 0.0, "t_first_token": 0.1, "t_done": 0.2}}
    return b": ok\n\n" + events + frame(final)


class Fake:
    """An SSE server whose responses the test scripts per (prompt, ignore_eos)."""

    def __init__(self, responses, stall=False):
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def do_POST(handler):
                request = json.loads(handler.rfile.read(int(handler.headers["Content-Length"])))
                handler.send_response(200)
                handler.send_header("Content-Type", "text/event-stream")
                handler.end_headers()
                data = responses[request["prompt"], request["ignore_eos"]]
                handler.wfile.write(data[:5])
                handler.wfile.flush()
                if stall:
                    time.sleep(3)
                handler.wfile.write(data[5:])

            def log_message(handler, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


PROMPT_IDS = [1, 2]
TEXT = "1 2"  # IdCodec-style text: the ids written out
E_TOKENS = [3, 4, 5]


def encode(text):
    return [int(x) for x in text.split()]


def test_a_recorded_response_replays_byte_for_byte():
    data = body(E_TOKENS, PROMPT_IDS)
    fake = Fake({(TEXT, True): data, (TEXT, False): data})
    try:
        record = gpu.capture(fake.url, TEXT, True, timeout=5, deadline=10)
    finally:
        fake.close()
    assert record["problem"] is None and record["status"] == 200
    assert gpu.parse_capture(record, V) == E_TOKENS
    with gpu.Replay({(TEXT, True): record}) as url:
        tokens, final = harness.stream(url, TEXT, 3, ignore_eos=True, vocab_size=V, timeout=5)
    assert tokens == E_TOKENS and final["prompt_token_ids"] == PROMPT_IDS


def test_a_capture_past_its_deadline_replays_as_malformed():
    data = body(E_TOKENS, PROMPT_IDS)
    fake = Fake({(TEXT, True): data}, stall=True)
    try:
        record = gpu.capture(fake.url, TEXT, True, timeout=5, deadline=1)
    finally:
        fake.close()
    assert "deadline" in record["problem"]
    assert gpu.parse_capture(record, V) is None
    with gpu.Replay({(TEXT, True): record}) as url:
        with pytest.raises(harness.Malformed, match="HTTP 502"):
            harness.stream(url, TEXT, 3, ignore_eos=True, vocab_size=V, timeout=5)


def test_parse_capture_refuses_what_the_harness_refuses():
    good = {"problem": None, "status": 200, "content_type": "text/event-stream",
            "body": base64.b64encode(body(E_TOKENS, PROMPT_IDS)).decode()}
    assert gpu.parse_capture(good, V) == E_TOKENS
    assert gpu.parse_capture(good | {"status": 500}, V) is None
    assert gpu.parse_capture(good | {"content_type": "text/plain"}, V) is None
    truncated = base64.b64encode(body(E_TOKENS, PROMPT_IDS)[:-2]).decode()
    assert gpu.parse_capture(good | {"body": truncated}, V) is None
    assert gpu.parse_capture(good, 4) is None  # token 5 is not in a vocabulary of 4


def steps_for(continuation, top1=None):
    """Stored judge steps that agree with `continuation`, except at the steps in top1."""
    top1 = top1 or {}
    out = []
    for i, t in enumerate(continuation):
        best = top1.get(i, t)
        others = ([t] if t != best else []) + [x for x in range(V) if x not in (best, t)]
        others = others[:4]
        logits = [10.0, 9.0, 8.0, 7.0, 6.0]
        token_logit = 10.0 if t == best else logits[1 + others.index(t)]
        out.append({"token": t, "token_logit": token_logit, "top_ids": [best, *others],
                    "top_logits": logits, "finite": True})
    return out


def readback():
    return {**harness.PINNED, "environment": {"CUDA_VISIBLE_DEVICES": "0"},
            "sdp_enabled": {n: n == "math" for n in harness.SDP_BACKENDS},
            "cudnn_allow_tf32": True, "deterministic_algorithms": False}


@pytest.mark.parametrize("o_disagrees", [False, True])
def test_stored_judges_through_run_b1(o_disagrees):
    data = body(E_TOKENS, PROMPT_IDS)
    captures = {(TEXT, m): {"problem": None, "status": 200, "content_type": "text/event-stream",
                            "body": base64.b64encode(data).decode()}
                for m in (True, False)}
    r_scores = [{"prompt_ids": PROMPT_IDS, "continuation": E_TOKENS,
                 "steps": steps_for(E_TOKENS)}]
    o_scores = [{"prompt_ids": PROMPT_IDS, "continuation": E_TOKENS,
                 "steps": steps_for(E_TOKENS, {1: 6} if o_disagrees else None)}]
    with gpu.Replay(captures) as url:
        result = harness.run_b1(
            [("p0", TEXT)], base_url=url, encode=encode, vocab_size=V, eos_ids={7},
            max_new_tokens=3, r_score=gpu.stored_judge(r_scores),
            o_score=gpu.stored_judge(o_scores), r_greedy=lambda ids: E_TOKENS,
            settings={p: readback() for p in harness.PARTIES}, timeout=5, deadline=10,
        )
    summary = result["summary"]
    assert summary["comparisons"]["e_by_o"]["steps"] == 3
    if o_disagrees:
        assert summary["verdict"] == "fail"
        assert any("e_by_o diverges at steps [1]" in f for f in summary["failures"])
    else:
        assert summary["verdict"] == "pass", summary["failures"] + summary["invalid"]
    json.dumps(result)


def test_a_stored_judge_refuses_a_query_it_never_scored():
    judge = gpu.stored_judge([{"prompt_ids": [1], "continuation": [2], "steps": steps_for([2])}])
    assert judge([1], [2])[0].top_ids[0] == 2
    with pytest.raises(KeyError):
        judge([1], [3])


class Gated:
    """An SSE server that sends each response's first token line but holds the blank line that
    completes the event until the test releases it, and logs when each request arrived, to check
    the send rules (B1-batch §3): G1 waits for a complete first token event, G2 keeps order."""

    def __init__(self, n):
        self.arrived, self.release = [], [threading.Event() for _ in range(n)]
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def do_POST(handler):
                request = json.loads(handler.rfile.read(int(handler.headers["Content-Length"])))
                k = int(request["prompt"])
                outer.arrived.append(k)
                handler.send_response(200)
                handler.send_header("Content-Type", "text/event-stream")
                handler.end_headers()
                handler.wfile.write(b": ok\n\n")
                rest = body(E_TOKENS, [k])[len(b": ok\n\n"):]
                cut = rest.index(b"\n\n") + 1
                handler.wfile.write(rest[:cut])      # the data line, not the closing blank line
                handler.wfile.flush()
                outer.release[k].wait(10)
                handler.wfile.write(rest[cut:])

            def log_message(handler, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"


def gpu_capture(url, n, sending):
    return gpu.capture_batch(url, [(str(k), True) for k in range(n)], sending, timeout=10,
                             deadline=20)


def harness_capture(url, n, sending):
    return harness.capture_concurrent(url, [(str(k), len(E_TOKENS), True) for k in range(n)],
                                      sending, vocab_size=V, timeout=10, deadline=20)


@pytest.mark.parametrize("sending", ["staggered", "all"])
@pytest.mark.parametrize("capture", [gpu_capture, harness_capture])
def test_capture_batch_send_rules(sending, capture):
    n = 4
    gated = Gated(n)
    out = {}

    def run():
        out["records"] = capture(gated.url, n, sending)

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.5)
    if sending == "staggered":
        assert gated.arrived == [0], "request 1 was sent before request 0's first token"
        for k in range(n):
            gated.release[k].set()
            time.sleep(0.3)
            assert gated.arrived == list(range(min(k + 2, n)))
    else:
        # G2: every request is sent before any response has started (each first token is held).
        # Arrival order at this threaded test server is not deterministic; the engine's own
        # arrival order is checked on its trace (b1_batch_coverage).
        assert sorted(gated.arrived) == list(range(n)), "G2 waited on a response before sending"
        for e in gated.release:
            e.set()
    t.join(20)
    records = out["records"]
    if capture is harness_capture:
        assert all(not isinstance(r, harness.Malformed) for r in records), records
        assert [r[0] for r in records] == [E_TOKENS] * n
    else:
        assert [r["status"] for r in records] == [200] * n
        assert all(not r["problem"] for r in records)
        assert all(r["t_send_ns"] <= r["t_eof_ns"] for r in records)
        assert [gpu.parse_capture(r, V) for r in records] == [E_TOKENS] * n
    gated.server.shutdown()
    gated.server.server_close()


@pytest.mark.parametrize("chunks,released_at", [
    # A comment that mentions token_id is not a token event.
    ([b': "token_id"\n\n', b'data: {"token_id": 1, "text": ""}\n', b"\n"], 2),
    # CRLF framing, split inside the line ending.
    ([b'data: {"token_id": 1, "text": ""}\r', b"\n\r", b"\n"], 2),
    # The blank line closing the event arrives on its own.
    ([b'data: {"token_id": 1, "text": ""}\n', b"\n"], 1),
])
def test_first_token_watch_releases_on_a_complete_token_event(chunks, released_at):
    watch = harness.FirstTokenWatch(V)
    seen = [watch.feed(c) for c in chunks]
    assert seen.index(True) == released_at


def test_non_finite_judge_steps_survive_the_json_handoff():
    """A NaN or infinite logit must reach the parent's verdict, not break the strict JSON file."""
    from scripts import b1_run_support as support

    nan, inf = float("nan"), float("inf")
    steps = [harness.Step(1, nan, (1, 2), (nan, -inf), False), harness.Step(2, 0.5, (2,), (0.5,),
                                                                            True)]
    text = support.encode_json({"scores": [{"prompt_ids": [0], "continuation": [1, 2],
                                            "steps": gpu.steps_json(steps)}]})
    scores = json.loads(text)["scores"]
    back = gpu.stored_judge(scores)([0], [1, 2])
    assert [s.finite for s in back] == [False, True] and back[1].token_logit == 0.5
    assert back[0].top_logits[1] == -inf and back[0].token_logit != back[0].token_logit
