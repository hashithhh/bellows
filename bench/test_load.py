import asyncio
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import random
import socket
from threading import Thread
import time

import httpx
import pytest

from bench.load import Workload, closed_loop, poisson, request
from scripts.measurement import summarize


WORKLOAD = Workload("fixture", (7,), 3)
COUNT = 12
PAYLOAD = {"prompt": "fixture", "max_new_tokens": 3, "ignore_eos": True}
FINAL = {
    "done": True,
    "reason": "length",
    "num_tokens": 3,
    "text": "",
    "prompt_token_ids": [7],
    "error": None,
    "timing": {"t_submit": 0.0, "t_first_token": 0.0, "t_done": 0.0},
}


def frame(event):
    return b"data: " + json.dumps(event).encode("utf-8") + b"\n\n"


@contextmanager
def mock_server():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def do_POST(self):
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b": heartbeat\n\n")
            time.sleep(0.060)
            self.wfile.write(frame({"token_id": 10, "text": ""})[:-1])
            time.sleep(0.030)
            self.wfile.write(b"\n")
            for token in (11, 12):
                time.sleep(0.055)
                self.wfile.write(frame({"token_id": token, "text": ""}))
            self.wfile.write(frame(FINAL))

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests
        finally:
            server.shutdown()
            worker.join()


@pytest.mark.parametrize("mode", ["closed", "poisson"])
def test_load_recovers_injected_delays(mode, tmp_path):
    async def run(url):
        limits = httpx.Limits(max_connections=COUNT)
        async with httpx.AsyncClient(base_url=url, trust_env=False, limits=limits) as client:
            if mode == "closed":
                return await closed_loop(client, WORKLOAD, count=COUNT, concurrency=2)
            return await poisson(client, WORKLOAD, count=COUNT, rate=24, seed=42)

    with mock_server() as (url, requests):
        samples = asyncio.run(run(url))

    records = [sample.record() for sample in samples]
    raw = tmp_path / "samples.jsonl"
    raw.write_text("".join(json.dumps(record) + "\n" for record in records))
    summary = summarize(raw, COUNT, warmup=0)
    if mode == "poisson":
        lag = [record["metrics"]["send_lag_ms"] for record in records]
        summary["send_lag_ms"]["max"] = max(lag)
    (tmp_path / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"{mode}: {json.dumps(summary, sort_keys=True)} raw={raw}")

    assert requests == [("/generate", PAYLOAD)] * COUNT
    assert [sample.request_id for sample in samples] == list(range(COUNT))
    for record in records:
        first, second, third = record["token_ns"]
        assert record["metrics"]["ttft_ms"] == (first - record["send_ns"]) / 1_000_000
        assert record["metrics"]["itl_ms"] == [(second - first) / 1_000_000, (third - second) / 1_000_000]

    if mode == "closed":
        assert all(sample.scheduled_ns is None for sample in samples)
        assert all(before.done_ns <= after.send_ns for before, after in zip(samples, samples[2:]))
    else:
        rng = random.Random(42)
        scheduled_ns = [sample.scheduled_ns for sample in samples]
        for before, after in zip(scheduled_ns, scheduled_ns[1:]):
            assert abs((after - before) - round(rng.expovariate(24) * 1_000_000_000)) <= 1
        assert lag == [(sample.send_ns - sample.scheduled_ns) / 1_000_000 for sample in samples]
        assert summary["send_lag_ms"]["sample_count"] == COUNT
        assert min(lag) >= -1
        assert max(lag) <= 18, f"late dispatch: {max(lag):.3f} ms"
        assert samples[1].send_ns < samples[0].done_ns

    assert summary["ttft_ms"]["sample_count"] == COUNT
    assert summary["itl_ms"]["sample_count"] == 2 * COUNT
    for percentile in ("p50", "p95"):
        assert 85 <= summary["ttft_ms"][percentile] <= 108
        assert 50 <= summary["itl_ms"][percentile] <= 72


def test_load_rejects_terminal_event_without_a_complete_frame():
    tokens = b"".join(frame({"token_id": token, "text": ""}) for token in (10, 11, 12))

    def truncated(_request):
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=tokens + frame(FINAL)[:-1],
        )

    async def run():
        transport = httpx.MockTransport(truncated)
        async with httpx.AsyncClient(base_url="http://mock", transport=transport) as client:
            await request(client, WORKLOAD, 0)

    with pytest.raises(ValueError, match="before a frame was complete"):
        asyncio.run(run())
