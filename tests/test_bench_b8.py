"""B8 client against a fake vLLM-shaped SSE server: token boundaries, coalescing, ratios."""

import json
import socket
import threading
import time

import pytest

from bench import b8

httpx = pytest.importorskip("httpx")
uvicorn = pytest.importorskip("uvicorn")
fastapi = pytest.importorskip("fastapi")


def fake_vllm(chunking, done=True):
    """chunking: token counts per chunk, e.g. [1, 1, 2] -> the third chunk carries two tokens."""
    from fastapi.responses import StreamingResponse

    app = fastapi.FastAPI()

    @app.post("/v1/completions")
    async def completions(body: dict):
        assert body["stream"] and body["return_token_ids"] and body["ignore_eos"]
        assert body["temperature"] == 0 and body["model"] == b8.SERVED_NAME

        async def gen():
            n = 0
            for i, k in enumerate(chunking):
                ids = list(range(100 + n, 100 + n + k))
                n += k
                last = i == len(chunking) - 1
                yield "data: " + json.dumps({"choices": [{
                    "text": "x", "token_ids": ids,
                    "finish_reason": "length" if last else None}]}) + "\n\n"
            if done:
                yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    return app


@pytest.fixture
def serve():
    servers = []

    def start(app):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        while not server.started:
            time.sleep(0.02)
        servers.append((server, thread, sock))
        return f"http://127.0.0.1:{sock.getsockname()[1]}"
    yield start
    for server, thread, sock in servers:
        server.should_exit = True
        thread.join(10)
        sock.close()


def test_vllm_cohort_counts_tokens_and_coalesced_chunks(serve):
    url = serve(fake_vllm([1, 1, 2]))
    r = b8.vllm_cohort(url, 2, prompt_ids=(5,) * 4, output_tokens=4, count=4)
    assert r["requests"] == 4 and r["coalesced_chunks"] == 4
    assert r["token_ids"] == [[100, 101, 102, 103]] * 4
    assert len(r["itl_ms"]) == 4 * 3          # coalesced tokens share a timestamp: one 0 gap each
    assert sum(1 for g in r["itl_ms"] if g == 0) == 4


def test_vllm_cohort_refuses_a_stream_without_done(serve):
    url = serve(fake_vllm([1, 1, 1], done=False))
    with pytest.raises(ExceptionGroup):
        b8.vllm_cohort(url, 1, prompt_ids=(5,), output_tokens=3, count=1)


def test_vllm_records_end_at_eof_and_keep_outcomes(serve):
    url = serve(fake_vllm([1, 1, 1]))
    r = b8.vllm_cohort(url, 1, prompt_ids=(5,), output_tokens=3, count=2)
    for rec in r["records"]:
        assert rec["outcome"] == "length" and rec["done_ns"] >= rec["token_ns"][-1]


def test_comparison_divides_pooled_percentiles():
    def cohort(ttft, itl, tput):
        return {"ttft_ms": ttft, "itl_ms": itl, "throughput_tok_s": tput}
    trials = [{"bellows": cohort([10, 20], [1, 3], 100.0), "vllm": cohort([5, 5], [1, 1], 400.0)},
              {"bellows": cohort([30, 40], [5, 7], 300.0), "vllm": cohort([5, 10], [1, 2], 400.0)}]
    c = b8.comparison(trials)
    # Bellows TTFT pooled [10, 20, 30, 40]: p50 rank 2 -> 20, p95 rank 4 -> 40.
    assert c["bellows"]["ttft_p50_ms"] == 20 and c["bellows"]["ttft_p95_ms"] == 40
    assert c["vllm"]["ttft_p50_ms"] == 5 and c["vllm"]["ttft_p95_ms"] == 10
    assert c["bellows_over_vllm"]["ttft_p50_ms"] == 4 and c["bellows_over_vllm"]["ttft_p95_ms"] == 4
    assert c["bellows_over_vllm"]["throughput_p50_tok_s"] == 0.25


def test_coalesced_vllm_frames_stop_the_campaign(serve, monkeypatch, tmp_path):
    from contextlib import contextmanager

    from bench import sweep

    url = serve(fake_vllm([1, 1, 2]))

    @contextmanager
    def fake_server(command, log_path, port):
        yield url

    monkeypatch.setattr(b8, "vllm_server", fake_server)
    monkeypatch.setattr(b8, "engine_versions", lambda python: {"torch": "x"})
    monkeypatch.setattr(sweep, "PROMPT_IDS", (5,) * 4)
    monkeypatch.setattr(sweep, "OUTPUT_TOKENS", 4)
    monkeypatch.setattr(sweep, "REQUESTS", 2)
    with pytest.raises(RuntimeError, match="no per-token boundaries"):
        b8.vllm_trial(tmp_path, "/m", "/v/bin/python", 0)
    assert (tmp_path / "vllm-0" / "warmup.json").exists()       # records kept
    assert not (tmp_path / "vllm-0" / "measured.json").exists()  # stopped before measuring


def test_comparison_refuses_a_zero_vllm_percentile():
    def cohort(itl):
        return {"ttft_ms": [5.0], "itl_ms": itl, "throughput_tok_s": 1.0}
    with pytest.raises(ValueError):
        b8.comparison([{"bellows": cohort([1.0]), "vllm": cohort([0.0])}])


def test_vllm_cohort_refuses_a_short_stream(serve):
    url = serve(fake_vllm([1, 1]))
    with pytest.raises(ExceptionGroup):
        b8.vllm_cohort(url, 1, prompt_ids=(5,), output_tokens=3, count=1)


def test_command_and_ratios():
    cmd = b8.vllm_command("/v/bin/python", "/m", 9)
    assert cmd[0] == "/v/bin/vllm" and "--enforce-eager" in cmd and "--disable-prefix-caching" in cmd
    assert cmd[cmd.index("--max-num-seqs") + 1] == "16"
    assert cmd[cmd.index("--max-num-batched-tokens") + 1] == "4096"
    a = {"ttft_p50_ms": 30, "ttft_p95_ms": 60, "itl_p50_ms": 20, "itl_p95_ms": 40,
         "throughput_tok_s": 100}
    b = {"ttft_p50_ms": 15, "ttft_p95_ms": 30, "itl_p50_ms": 10, "itl_p95_ms": 10,
         "throughput_tok_s": 400}
    r = b8.ratios(a, b)
    assert r["ttft_p50_ms_bellows_over_vllm"] == 2 and r["itl_p95_ms_bellows_over_vllm"] == 4
    assert r["throughput_bellows_over_vllm"] == 0.25


def test_row_carries_both_engines_ratios_and_agreement():
    base = {"ttft_p50_ms": 2.0, "ttft_p95_ms": 2.0, "itl_p50_ms": 2.0, "itl_p95_ms": 2.0,
            "throughput_tok_s": 10.0}
    bellows = {**base, "reference_ids": [1, 2]}
    vllm = {**base, "throughput_tok_s": 40.0, "coalesced_chunks": 0,
            "token_ids": [[1, 2], [1, 3], [1, 2], [1, 2]]}
    m = b8.row(bellows, vllm)["metrics"]
    assert not any("_over_" in k for k in m)
    assert m["vllm_throughput_tok_s"] == 40.0
    assert m["vllm_agreement_with_bellows"] == 0.75 and m["vllm_coalesced_chunks"] == 0
    assert m["bellows_ttft_p50_ms"] == m["vllm_ttft_p50_ms"] == 2.0
