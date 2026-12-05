import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
import time

from bench.vllm.smoke import completion, MODEL


def test_completion_smoke_recovers_the_mock_delay():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            time.sleep(0.04)
            body = json.dumps({
                "model": MODEL,
                "choices": [{"finish_reason": "length"}],
                "usage": {"prompt_tokens": 128, "completion_tokens": 128},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            base_url = f"http://127.0.0.1:{server.server_port}"
            reading = completion(base_url)
            assert 40 <= reading["metrics"]["completion_latency_ms"] <= 540
            ticks = iter([1_000_000, 43_000_000])
            assert completion(base_url, now=lambda: next(ticks))["metrics"]["completion_latency_ms"] == 42
        finally:
            server.shutdown()
            worker.join()
    assert len(requests) == 2
    assert all(path == "/v1/completions" and body["prompt"] == [23811] * 128
               and body["max_tokens"] == 128 and body["ignore_eos"] for path, body in requests)
