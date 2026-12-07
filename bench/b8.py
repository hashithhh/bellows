"""B8: the same load on vLLM and on Bellows (bench/prereg/DRAFT-B8.md, unsigned; ADR-006).

Bellows side: the continuous arm of bench/sweep.py (a fresh party per trial). vLLM side: one
`vllm serve` from the separate X2 environment (vLLM 0.34.0), launched per trial, driven by the
same closed-loop client shape and clock (perf_counter_ns at send and at each complete SSE frame).

Token boundaries on vLLM (checked in the 0.34.0 source, entrypoints/openai/completion): with
`stream=true` and `return_token_ids=true` every chunk carries the delta `token_ids` it adds, and
the server's `stream_interval` defaults to 1. A chunk may still carry several tokens if the
server merges outputs a slow reader has not taken yet; those tokens share the chunk's receive
time and are counted (`coalesced_chunks`), and a trial with any is reported, not hidden.

ADR-006: the comparison is the measured ratio Bellows / vLLM per percentile. No "faster than".
"""

import argparse
import asyncio
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from bench import sweep

VLLM_PYTHON = Path.home() / "projects/bellows-codex/.venv/vllm-smoke/bin/python"
SERVED_NAME = "Qwen/Qwen3-0.6B"
LEVEL = 16
READY_S = 300


def vllm_command(python, model_dir, port):
    """DRAFT-B8's settings: max context 2,048, 16 sequences, 4,096-token budget, eager, no
    prefix caching, BF16, 0.90 of the GPU."""
    return [str(Path(python).with_name("vllm")), "serve", str(model_dir),
            "--served-model-name", SERVED_NAME, "--host", "127.0.0.1", "--port", str(port),
            "--dtype", "bfloat16", "--max-model-len", str(sweep.MAX_CONTEXT),
            "--gpu-memory-utilization", "0.90", "--enforce-eager",
            "--max-num-seqs", str(sweep.MAX_BATCH), "--max-num-batched-tokens", "4096",
            "--disable-prefix-caching", "--generation-config", "vllm"]


@contextmanager
def vllm_server(command, log_path, port):
    import httpx

    env = {**os.environ, "HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1"}
    with open(log_path, "x") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                  start_new_session=True)
    try:
        deadline = time.monotonic() + READY_S
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"vLLM exited at startup ({server.returncode}); see {log_path}")
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("vLLM not healthy before the deadline")
            time.sleep(1)
        yield f"http://127.0.0.1:{port}"
    finally:
        try:
            os.killpg(server.pid, signal.SIGTERM)
            server.wait(timeout=60)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait(timeout=10)


async def vllm_request(client, prompt_ids, output_tokens, request_id):
    """One streamed completion. Returns (Sample, token ids, coalesced chunk count)."""
    from bench.load import Sample

    body = {"model": SERVED_NAME, "prompt": list(prompt_ids), "max_tokens": output_tokens,
            "temperature": 0, "ignore_eos": True, "stream": True, "return_token_ids": True}
    token_ns, ids, coalesced, finish = [], [], 0, None
    async with asyncio.timeout(sweep.DEADLINE_S):
        send_ns = time.perf_counter_ns()
        async with client.stream("POST", "/v1/completions", json=body) as response:
            if response.status_code != 200:
                raise ValueError(f"vLLM HTTP {response.status_code}")
            async for event, received_ns in vllm_frames(response):
                if event is None:      # [DONE]
                    break
                choice = event["choices"][0]
                delta = choice.get("token_ids") or []
                if len(delta) > 1:
                    coalesced += 1
                ids.extend(delta)
                token_ns.extend([received_ns] * len(delta))
                finish = choice.get("finish_reason") or finish
    if len(ids) != output_tokens or finish != "length":
        raise ValueError(f"vLLM streamed {len(ids)} tokens, finish {finish!r}")
    return Sample(request_id, None, send_ns, tuple(token_ns), time.perf_counter_ns()), ids, \
        coalesced


async def vllm_frames(response):
    """(event, receive time) per SSE frame; event None for vLLM's closing `data: [DONE]`."""
    pending = b""
    async for chunk in response.aiter_bytes():
        received_ns = time.perf_counter_ns()
        pending += chunk.replace(b"\r\n", b"\n")
        while b"\n\n" in pending:
            frame, _, pending = pending.partition(b"\n\n")
            for line in frame.split(b"\n"):
                if line.startswith(b"data:"):
                    data = line[5:].strip()
                    yield (None if data == b"[DONE]" else json.loads(data)), received_ns


async def _vllm_closed_loop(base_url, prompt_ids, output_tokens, concurrency, count):
    import httpx

    from bench.load import frozen_heap

    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=base_url, timeout=sweep.DEADLINE_S,
                                 limits=limits) as client:
        async def worker(index):
            return [await vllm_request(client, prompt_ids, output_tokens, i)
                    for i in range(index, count, concurrency)]

        with frozen_heap():
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(worker(i)) for i in range(concurrency)]
    return sorted((r for t in tasks for r in t.result()), key=lambda r: r[0].request_id)


def vllm_cohort(base_url, concurrency=LEVEL, *, prompt_ids=None, output_tokens=None,
                count=None):
    out = asyncio.run(_vllm_closed_loop(
        base_url, sweep.PROMPT_IDS if prompt_ids is None else prompt_ids,
        sweep.OUTPUT_TOKENS if output_tokens is None else output_tokens, concurrency,
        sweep.REQUESTS if count is None else count))
    summary = sweep.summarize_cohort([s for s, _, _ in out], len(out[0][1]))
    summary["coalesced_chunks"] = sum(c for _, _, c in out)
    summary["token_ids"] = [ids for _, ids, _ in out]
    return summary


def ratios(bellows, vllm):
    """Bellows / vLLM at each percentile (ADR-006: report the ratio as measured)."""
    out = {}
    for name in ("ttft", "itl"):
        for p in ("p50", "p95"):
            key = f"{name}_{p}_ms"
            out[f"{key}_bellows_over_vllm"] = bellows[key] / vllm[key]
    out["throughput_bellows_over_vllm"] = bellows["throughput_tok_s"] / vllm["throughput_tok_s"]
    return out


def agreement(streams, reference):
    """Fraction of vLLM streams identical to Bellows' reference stream (reported, not gated:
    vLLM's own bf16 streams differ between batch compositions)."""
    return sum(1 for ids in streams if ids == reference) / len(streams)


def row(bellows, vllm):
    m = {}
    for name, r in (("bellows", bellows), ("vllm", vllm)):
        m[f"{name}_throughput_tok_s"] = r["throughput_tok_s"]
        for k in ("ttft_p50_ms", "ttft_p95_ms", "itl_p50_ms", "itl_p95_ms"):
            m[f"{name}_{k}"] = r[k]
    m.update(ratios(bellows, vllm))
    m["vllm_coalesced_chunks"] = vllm["coalesced_chunks"]
    m["vllm_agreement_with_bellows"] = agreement(vllm["token_ids"], bellows["reference_ids"])
    return {"warmup": False, "metrics": m}


def bellows_trial(root, work, model_dir, trial):
    """One fresh Bellows party running the continuous arm at concurrency 16 (bench/sweep.py)."""
    from scripts import b1_run_support as support

    d = work / f"bellows-{trial}"
    d.mkdir()
    config = d / "sweep.json"
    config.write_text(json.dumps({
        "model_dir": str(model_dir), "samples": str(d / "samples.jsonl"),
        "details": str(d / "details.json"), "levels": [LEVEL], "arms": ["continuous"],
        "warmup": 0, "n": 1}))
    evidence = d / "party"
    process = support.launch_party(root, "bench.sweep:party_entry", [str(config)],
                                   evidence=evidence, backend="mem_efficient", dtype="bf16",
                                   cuda_visible_devices="0")
    support.finish_party(process, evidence, backend="mem_efficient", dtype="bf16")
    return json.loads((d / "details.json").read_text())["trials"][0]["results"]["continuous"][
        str(LEVEL)]


def vllm_trial(work, model_dir, python, trial):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = vllm_command(python, model_dir, port)
    d = work / f"vllm-{trial}"
    d.mkdir()
    (d / "command.json").write_text(json.dumps(command))
    with vllm_server(command, d / "vllm.log", port) as url:
        vllm_cohort(url)                       # warm-up
        return vllm_cohort(url)


def run(args):
    samples = Path(os.environ["BELLOWS_SAMPLES"])  # set by scripts/measurement.py
    run_dir = samples.parent
    work = run_dir / "work"
    work.mkdir()
    root = Path(__file__).resolve().parents[1]
    trials = []
    for trial in range(args.n):
        order = ("bellows", "vllm") if trial % 2 == 0 else ("vllm", "bellows")
        got = {}
        for engine in order:
            got[engine] = (bellows_trial(root, work, args.model_dir, trial) if engine == "bellows"
                           else vllm_trial(work, args.model_dir, args.vllm_python, trial))
        r = row(got["bellows"], got["vllm"])
        trials.append({"trial": trial, "order": order, "metrics": r["metrics"]})
        with samples.open("a", encoding="utf-8") as out:
            out.write(json.dumps(r) + "\n")
    (run_dir / "details.json").write_text(json.dumps({"trials": trials}, indent=1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    counted = sub.add_parser("run", help="the registered B8 campaign, under measurement.py")
    counted.add_argument("--model-dir", type=Path, required=True)
    counted.add_argument("--vllm-python", type=Path, default=VLLM_PYTHON)
    counted.add_argument("--n", type=int, default=5)
    dry = sub.add_parser("dry", help="one vLLM warm-up + cohort, outside measurement.py")
    dry.add_argument("--model-dir", type=Path, required=True)
    dry.add_argument("--vllm-python", type=Path, default=VLLM_PYTHON)
    dry.add_argument("--out", type=Path, required=True, help="new directory for this attempt")
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args)
        return 0
    args.out.mkdir(parents=True)
    measured = vllm_trial(args.out, args.model_dir, args.vllm_python, 0)
    (args.out / "vllm-cohort.json").write_text(json.dumps(measured))
    print(json.dumps({k: v for k, v in measured.items()
                      if k not in ("ttft_ms", "itl_ms", "token_ids")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
