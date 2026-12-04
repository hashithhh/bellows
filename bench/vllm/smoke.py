"""Run the single-configuration X2 vLLM smoke test under measurement.py."""

from contextlib import contextmanager
from importlib.metadata import version
from itertools import repeat
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from scripts.measurement import capture_environment, environment_errors


MODEL = "Qwen/Qwen3-0.6B"
MAX_MODEL_LEN = 256
MEMORY_UTILIZATION = 0.90
PROMPT_TOKENS = 128
OUTPUT_TOKENS = 128
WARMUP = 3
N = 20
PORT = 8765
REQUEST_TIMEOUT = 60
MAX_RESPONSE_BYTES = 1_048_576
MEMORY_FAILURES = ("cuda out of memory", "no available memory for the cache blocks",
                   "to serve at least one request with the models's max seq len",
                   "to serve at least one request with the model's max seq len",
                   "maximum sequence length that can be served")


def open_local(request, timeout):
    return build_opener(ProxyHandler({})).open(request, timeout=timeout)


def completion(base_url, now=time.perf_counter_ns):
    body = json.dumps({
        "model": MODEL,
        "prompt": list(repeat(23811, PROMPT_TOKENS)),
        "max_tokens": OUTPUT_TOKENS,
        "temperature": 0,
        "ignore_eos": True,
        "stream": False,
    }).encode()
    request = Request(f"{base_url}/v1/completions", data=body, headers={"Content-Type": "application/json"})
    start = now()
    with open_local(request, REQUEST_TIMEOUT) as response:
        data = response.read(MAX_RESPONSE_BYTES + 1)
        end = now()
        if response.status != 200 or len(data) > MAX_RESPONSE_BYTES:
            raise ValueError("unexpected HTTP response status or size")
    payload = json.loads(data)
    usage = payload["usage"]
    if (
        payload["model"] != MODEL or len(payload["choices"]) != 1
        or payload["choices"][0]["finish_reason"] != "length"
        or usage["prompt_tokens"] != PROMPT_TOKENS or usage["completion_tokens"] != OUTPUT_TOKENS
    ):
        raise ValueError(f"unexpected completion shape: {usage}")
    duration_ns = end - start
    if duration_ns <= 0 or duration_ns > REQUEST_TIMEOUT * 1_000_000_000:
        raise ValueError("completion outside the timing deadline")
    return {
        "start_ns": start,
        "end_ns": end,
        "usage": usage,
        "metrics": {"completion_latency_ms": duration_ns / 1_000_000},
    }


def ensure_ready(server, base_url):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited at startup with status {server.returncode}")
        try:
            with open_local(f"{base_url}/health", 2) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError):
            pass
        time.sleep(1)
    raise TimeoutError("vLLM failed to become healthy before the startup deadline")


@contextmanager
def start_server(command, output):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", PORT))
    environment = {**os.environ, "HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1"}
    with output.open("x") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                  env=environment, start_new_session=True)
        try:
            yield server
        finally:
            try:
                os.killpg(server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            server.wait(timeout=30)


def during_request_boundary(server):
    snapshot = capture_environment()
    owned = []
    other = []
    for process in snapshot["other_gpu_processes"]:
        try:
            owner_session = os.getsid(process["pid"])
        except ProcessLookupError:
            owner_session = None
        (owned if owner_session == server.pid else other).append(process)
    snapshot["other_gpu_processes"] = other
    snapshot["server_gpu_processes"] = owned
    return snapshot


def smoke(model_path, samples):
    output = samples.with_name("vllm.log")
    command = [
        str(Path(sys.executable).with_name("vllm")), "serve", str(model_path),
        "--served-model-name", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
        "--dtype", "bfloat16", "--max-model-len", str(MAX_MODEL_LEN),
        "--gpu-memory-utilization", str(MEMORY_UTILIZATION), "--enforce-eager",
        "--max-num-seqs", "1", "--max-num-batched-tokens", str(MAX_MODEL_LEN),
        "--no-enable-prefix-caching", "--generation-config", "vllm",
    ]
    details = {
        "fit_verdict": "inconclusive",
        "vllm": version("vllm"),
        "max_model_len": MAX_MODEL_LEN,
        "gpu_memory_utilization": MEMORY_UTILIZATION,
        "server_command_line": command,
        "server_log": output.name,
        "clock": "client time.perf_counter_ns",
    }
    stage = "startup"
    try:
        print(shlex.join(command), flush=True)
        with start_server(command, output) as server, samples.open("a", buffering=1) as raw:
            base_url = f"http://127.0.0.1:{PORT}"
            ensure_ready(server, base_url)
            stage = "requests"
            for index in range(WARMUP + N):
                before = during_request_boundary(server)
                errors = environment_errors(before, 60)
                if errors:
                    raise RuntimeError(f"request {index + 1} environment: {errors}, snapshot: {before}")
                row = completion(base_url)
                raw.write(json.dumps({**row, "warmup": index < WARMUP, "environment_before": before}) + "\n")
            after = during_request_boundary(server)
            details["server_environment_end"] = after
            errors = environment_errors(after, 60)
            if errors:
                raise RuntimeError(f"final request environment: {errors}")
            stage = "shutdown"
        details["fit_verdict"] = "fits"
    except (Exception, KeyboardInterrupt) as error:
        details["error"] = str(error)
        details["stage"] = stage
        if stage == "startup" and output.exists():
            log = output.read_text(errors="replace").casefold()
            if any(message in log for message in MEMORY_FAILURES):
                details["fit_verdict"] = "does_not_fit_at_registered_settings"
        raise
    finally:
        with samples.with_name("details.json").open("x") as info:
            json.dump(details, info, indent=2)
            info.write("\n")


if __name__ == "__main__":
    smoke(Path(sys.argv[1]).resolve(strict=True), Path(os.environ["BELLOWS_SAMPLES"]))
