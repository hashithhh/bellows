"""CPU tests of the 1.4 baseline driver (bench/baseline_1_4.py) against a fake server."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from bench import baseline_1_4 as base
from bench.load import Sample, Workload


def frame(event):
    return b"data: " + json.dumps(event).encode() + b"\n\n"


@pytest.fixture
def server():
    connections = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            connections.append(("GET", self.client_address))
            payload = b'{"status": "ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            connections.append(("POST", self.client_address))
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for token in range(3):
                self.wfile.write(frame({"token_id": token, "text": ""}))
            self.wfile.write(frame({"done": True, "reason": "length", "num_tokens": 3, "text": "",
                                    "prompt_token_ids": [7], "error": None,
                                    "timing": {"t_submit": 0, "t_first_token": 0, "t_done": 0}}))
            self.close_connection = True

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", connections
    httpd.shutdown()
    httpd.server_close()


def test_each_request_opens_its_connection_before_the_clock(server):
    url, connections = server
    workload = Workload("x", (7,), 3, timeout_s=5)
    for i in range(2):
        sample = asyncio.run(base.one_request(url, workload, i))
        assert len(sample.token_ns) == 3
    # Per request: /health then /generate on the same connection; a new one for the next request.
    (g1, a1), (p1, b1), (g2, a2), (p2, b2) = connections
    assert (g1, p1, g2, p2) == ("GET", "POST", "GET", "POST")
    assert a1 == b1 and a2 == b2 and a1 != a2


def test_decode_throughput_uses_the_first_and_last_token():
    token_ns = tuple(1_000_000_000 + i * 10_000_000 for i in range(base.OUTPUT_TOKENS))
    sample = Sample(0, None, 900_000_000, token_ns, token_ns[-1] + 1)
    record = base.row(sample, warmup=True)
    assert record["warmup"] is True
    assert record["metrics"]["ttft_ms"] == pytest.approx(100.0)
    assert record["metrics"]["decode_tok_s"] == pytest.approx(100.0)  # 127 tokens / 1.27 s
    assert len(record["metrics"]["itl_ms"]) == base.OUTPUT_TOKENS - 1


def test_between_request_checks_set_the_server_pid_aside(monkeypatch):
    snapshot = {"ac_online": True, "power_limit_w": 60.0,
                "other_gpu_processes": [{"pid": 42, "name": "python", "gpu_memory_mib": "1500"}]}
    monkeypatch.setattr(base.measurement, "capture_environment", lambda: dict(snapshot))
    assert base.environment_between(42, 60.0)[1] == []
    assert base.environment_between(43, 60.0)[1] == ["other GPU compute processes present"]
    snapshot["power_limit_w"] = 75.0
    assert base.environment_between(42, 60.0)[1] == ["current power limit differs from 60 W"]
