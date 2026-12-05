"""Phase 1.4 single-stream baseline: client TTFT and decode throughput (bench/prereg/1.4.md).

Runs under scripts/measurement.py (lock, 60 W, nvidia-powerd, AC, idle checks at start and end)
with --warmup 3 --n 20. It starts Bellows' server as a D7 party (bf16, backend B, the same entry
point as the B1 run), sends the fixed workload one request at a time, and appends one row per
request to the runner's samples file. Between requests it checks AC, the power limit and the GPU
process list, with the server's own PID set aside. Any breach stops the attempt; the runner
then records it as invalid with the rows written so far.

The B1-strict and B1-bf16 passes at batch 1 for the same build are a precondition the operator
checks before the run (1.4.md); this script does not run them.
"""

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

import httpx

from bench.load import Workload, request
from scripts import b1_gpu as gpu
from scripts import b1_run_support as support
from scripts import measurement

PROMPT = " hello" * 128
PROMPT_IDS = (23811,) * 128
OUTPUT_TOKENS = 128
WARMUP, MEASURED = 3, 20
REQUEST_LIMIT_S = 60


def check_prompt(codec):
    ids = tuple(codec.encode(PROMPT))
    if ids != PROMPT_IDS:
        raise ValueError(f"the workload prompt tokenises to {len(ids)} ids, not 23811 x 128")


def environment_between(server_pid, power_w):
    snapshot = measurement.capture_environment()
    others = [p for p in snapshot["other_gpu_processes"] if p["pid"] != server_pid]
    errors = measurement.environment_errors(snapshot | {"other_gpu_processes": others}, power_w)
    return snapshot, errors


async def one_request(base_url, workload, request_id):
    """A fresh connection per request, opened (by a /health call) before the request clock."""
    async with httpx.AsyncClient(base_url=base_url, timeout=REQUEST_LIMIT_S) as client:
        health = await client.get("/health")
        if health.status_code != 200:
            raise ValueError(f"/health answered {health.status_code} before request {request_id}")
        return await request(client, workload, request_id)


def row(sample, warmup):
    record = sample.record()
    first, last = sample.token_ns[0], sample.token_ns[-1]
    record["metrics"]["decode_tok_s"] = (OUTPUT_TOKENS - 1) * 1_000_000_000 / (last - first)
    record["warmup"] = warmup
    return record


def run(args):
    samples = Path(os.environ["BELLOWS_SAMPLES"])  # set by scripts/measurement.py
    run_dir = samples.parent
    codec = gpu.Codec(args.model_dir)
    check_prompt(codec)
    workload = Workload(PROMPT, PROMPT_IDS, OUTPUT_TOKENS, timeout_s=REQUEST_LIMIT_S)
    work = run_dir / "work"
    work.mkdir()
    port = gpu.free_port()
    base = f"http://127.0.0.1:{port}"
    config = work / "e.json"
    config.write_text(json.dumps({
        "model_dir": str(args.model_dir), "dtype": "bfloat16", "port": port,
        "max_len": len(PROMPT_IDS) + OUTPUT_TOKENS, "eos_ids": list(gpu.EOS_IDS),
        "stop_file": str(work / "stop"),
    }))
    backend = gpu.TIERS["bf16"][2]
    process, evidence = gpu.party(run_dir, "E", "serve_entry", backend, "bf16", config)
    checks = []
    try:
        gpu.wait_healthy(base, process)
        for index in range(WARMUP + MEASURED):
            snapshot, errors = environment_between(process.pid, args.power_w)
            checks.append({"before_request": index, "server_pid": process.pid, **snapshot,
                           "errors": errors})
            if errors:
                raise RuntimeError(f"before request {index}: {errors}")
            sample = asyncio.run(one_request(base, workload, index))
            with samples.open("a", encoding="utf-8") as out:
                out.write(json.dumps(row(sample, index < WARMUP)) + "\n")
        snapshot, errors = environment_between(process.pid, args.power_w)
        checks.append({"after_last_request": True, "server_pid": process.pid, **snapshot,
                       "errors": errors})
        if errors:
            raise RuntimeError(f"after the last request: {errors}")
    finally:
        (work / "stop").touch()
        support.write_json(run_dir / "details.json", {
            "between_request_checks": checks, "server_backend": backend,
            "workload": {"prompt": PROMPT, "prompt_tokens": len(PROMPT_IDS),
                         "output_tokens": OUTPUT_TOKENS, "warmup": WARMUP, "n": MEASURED},
        })
        support.finish_party(process, evidence, backend=backend, dtype="bf16", timeout=120)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--power-w", type=float, default=60.0)
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
