"""Phase 4.1: throughput, TTFT and inter-token latency across closed-loop concurrency levels.

One cohort = REQUESTS fixed-length requests (B2 draft: 128 x " hello" in, 32 tokens out, EOS
ignored) sent by `concurrency` closed-loop clients over loopback HTTP. Each arm is one engine
behind the real server, so every arm pays the same HTTP and SSE cost:

- sequential: the Phase 1/2 `Engine`, one request at a time (the 1.4 baseline path, paged pool);
- static: the same `BatchEngine` with `static=True` (4.2): a batch forms only when the last one
  has fully drained, so nobody joins mid-flight (the naive static-batching baseline);
- continuous: the Phase 3 `BatchEngine`, requests join and leave between steps.

Run under scripts/measurement.py; one sample row per trial holds every (arm, concurrency)
cohort's metrics. Nothing here is a ledger value until the B2/B4 registrations are signed and
B1 at batch > 1 has passed (Phase 3).
"""

import argparse
import asyncio
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

CONCURRENCY = (1, 2, 4, 8, 16, 32)
ARMS = ("sequential", "static", "continuous")
PROMPT = " hello" * 128
PROMPT_IDS = (23811,) * 128      # checked on the pinned tokenizer before any cohort
OUTPUT_TOKENS = 32
REQUESTS = 64                    # a multiple of every concurrency level
BLOCK_SIZE, BLOCKS = 16, 320     # 16 running x 10 blocks = 160: no preemption in this workload
MAX_CONTEXT, MAX_BATCH = 2048, 16
DEADLINE_S = 120


def percentile(values, p):
    """The one-based rank ceil(p * N) of the sorted values: the rule every Bellows result uses."""
    if not values:
        raise ValueError("no samples")
    ordered = sorted(values)
    return ordered[math.ceil(p * len(ordered)) - 1]


def summarize_cohort(samples, output_tokens):
    """Throughput over first send to last EOF; TTFT and inter-token gaps from client clocks."""
    if not samples:
        raise ValueError("empty cohort")
    if any(len(s.token_ns) != output_tokens for s in samples):
        raise ValueError("a request streamed the wrong number of tokens")
    elapsed_s = (max(s.done_ns for s in samples) - min(s.send_ns for s in samples)) / 1e9
    ttft = [(s.token_ns[0] - s.send_ns) / 1e6 for s in samples]
    itl = [(b - a) / 1e6 for s in samples for a, b in zip(s.token_ns, s.token_ns[1:])]
    return {
        "requests": len(samples),
        "elapsed_s": elapsed_s,
        "throughput_tok_s": len(samples) * output_tokens / elapsed_s,
        "ttft_ms": ttft,
        "itl_ms": itl,
        "ttft_p50_ms": percentile(ttft, 0.50), "ttft_p95_ms": percentile(ttft, 0.95),
        "itl_p50_ms": percentile(itl, 0.50) if itl else None,
        "itl_p95_ms": percentile(itl, 0.95) if itl else None,
        # Raw per-request records (B2: every request's timestamps and token count are kept).
        "records": [s.record() for s in samples],
    }


async def _cohort(base_url, workload, concurrency, count):
    import httpx

    from bench.load import closed_loop

    # One persistent connection per client: connection setup stays out of the timed requests.
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=base_url, timeout=DEADLINE_S, limits=limits) as client:
        if (await client.get("/health")).status_code != 200:
            raise RuntimeError("server not healthy")
        return await closed_loop(client, workload, count=count, concurrency=concurrency)


def cohort(base_url, concurrency, *, prompt=None, prompt_ids=None, output_tokens=None,
           count=None):
    from bench.load import Workload

    workload = Workload(PROMPT if prompt is None else prompt,
                        PROMPT_IDS if prompt_ids is None else tuple(prompt_ids),
                        OUTPUT_TOKENS if output_tokens is None else output_tokens,
                        timeout_s=DEADLINE_S)
    samples = asyncio.run(_cohort(base_url, workload, concurrency,
                                  REQUESTS if count is None else count))
    summary = summarize_cohort(samples, workload.output_tokens)
    for record in summary["records"]:
        record["outcome"] = "length"     # bench.load.request accepts no other terminal event
    return summary


def build_engine(arm, model, pool, eos_ids, token_budget=None, max_len=MAX_CONTEXT):
    """token_budget None keeps the engine's default (max_len); B8 sets 4,096 (bench/prereg/B8.md).
    max_len: B10 serves Crucible at its 512-token context."""
    if arm == "sequential":
        from bellows.engine import Engine
        return Engine(model, max_len=max_len, eos_ids=eos_ids, kv_pool=pool)
    if arm in ("static", "continuous"):
        from bellows.batch_engine import BatchEngine
        return BatchEngine(model, max_len=max_len, eos_ids=eos_ids, kv_pool=pool,
                           max_batch=MAX_BATCH, static=arm == "static",
                           token_budget=token_budget)
    raise ValueError(f"unknown arm {arm!r}")


def arm_order(trial, arms):
    """Forward on even trials, reversed on odd ones, so no arm always runs on a cooler GPU
    (the B2 draft's sequential/static/continuous, then continuous/static/sequential)."""
    return tuple(arms) if trial % 2 == 0 else tuple(reversed(arms))


def run_arm(arm, model, codec, eos_ids, levels, make_pool, *, warmups=None, reference=False,
            token_budget=None, results=None, max_len=MAX_CONTEXT, workload=None):
    """Fresh pool, engine and server; one warm-up cohort (not timed into the results, but its
    records go to `warmups[arm]` when a dict is given); then one cohort per level.

    reference=True (B8 only) streams one more request after the timed cohorts and keeps its
    token ids: B8 compares vLLM's streams to it. B2 sends nothing beyond its two cohorts.
    Each cohort is put into `warmups` / `results` (when given) as soon as it completes, so a later
    failure in this arm leaves it with the caller."""
    from bench.b9 import serve, stream

    workload = workload or {}   # B10: cohort(prompt=..., prompt_ids=...) for another model
    engine = build_engine(arm, model, make_pool(), eos_ids, token_budget, max_len)
    engine.start()
    url, server, thread, sock = serve(engine, codec)
    try:
        warm = cohort(url, max(levels), **workload)  # warm-up: allocator, kernels and HTTP paths
        for record in warm["records"]:
            record["warmup"] = True
        if warmups is not None:
            warmups[arm] = warm
        results = {} if results is None else results
        for c in levels:
            results[c] = cohort(url, c, **workload)
            if hasattr(engine, "stats"):
                results[c]["engine_stats"] = dict(engine.stats)
        if reference:
            _, tokens, _ = asyncio.run(stream(url, PROMPT, OUTPUT_TOKENS))
            for r in results.values():
                r["reference_ids"] = [t for t, _ in tokens]
        return results
    finally:
        server.should_exit = True
        thread.join(30)
        sock.close()
        engine.stop()


def release():
    """Free the last arm's pool before the next one is allocated; returns CUDA bytes still
    allocated (0 off CUDA). b2-20261207-b3b6d09 ran out of the laptop's 6 GB at the 8th pool
    (trial 3) and was invalid: FastAPI 0.165 keeps an lru_cache in fastapi.dependencies.models
    keyed by each endpoint function, whose closure holds the engine and so its 587 MB pool.
    Found with gc.get_referrers on 2026-12-08. One app per process (bellows.server) never sees
    this; a benchmark that builds one app per arm does. Those caches only classify callables,
    so clearing them changes nothing but memory."""
    from fastapi.dependencies import models as fastapi_models

    for value in vars(fastapi_models).values():
        if callable(getattr(value, "cache_clear", None)):
            value.cache_clear()
    gc.collect()
    try:
        import torch
    except ImportError:
        return 0
    if not torch.cuda.is_available():
        return 0
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated()


def sample_row(trial, warmup, results):
    """measurement.py row: scalar per-cohort metrics named by arm and concurrency."""
    metrics = {}
    for arm, by_level in results.items():
        for c, r in by_level.items():
            key = f"{arm}_c{c}"
            metrics[f"{key}_throughput_tok_s"] = r["throughput_tok_s"]
            metrics[f"{key}_ttft_p50_ms"] = r["ttft_p50_ms"]
            metrics[f"{key}_ttft_p95_ms"] = r["ttft_p95_ms"]
            if r["itl_p50_ms"] is not None:
                metrics[f"{key}_itl_p50_ms"] = r["itl_p50_ms"]
                metrics[f"{key}_itl_p95_ms"] = r["itl_p95_ms"]
    # Paired within a trial (B2 draft): continuous / sequential is B2's ledger ratio.
    for base in ("sequential", "static"):
        if "continuous" in results and base in results:
            for c, r in results["continuous"].items():
                if c in results[base]:
                    metrics[f"continuous_over_{base}_c{c}"] = (
                        r["throughput_tok_s"] / results[base][c]["throughput_tok_s"])
    return {"trial": trial, "warmup": warmup, "metrics": metrics}


def party_entry(arguments):
    import torch

    from bellows.kv.allocator import KVPool
    from bellows.model import qwen3
    from scripts.b1_gpu import EOS_IDS, Codec

    config = json.loads(Path(arguments[0]).read_text())
    codec = Codec(config["model_dir"])
    if tuple(codec.encode(PROMPT)) != PROMPT_IDS:
        raise RuntimeError("sweep prompt does not tokenise as registered")
    model = qwen3.load(config["model_dir"], dtype=torch.bfloat16, device="cuda")

    def make_pool():
        return KVPool(model.config, BLOCKS, block_size=BLOCK_SIZE, dtype=model.dtype,
                      device="cuda")

    probe = make_pool()     # the pool every batched arm gets, as allocated (B8: log the KV pool)
    kv_pool = {"blocks": BLOCKS, "block_size": BLOCK_SIZE, "dtype": str(model.dtype),
               "bytes": probe.k.numel() * probe.k.element_size() * 2,
               "k_shape": list(probe.k.shape)}
    del probe
    baseline = release()      # the model alone: every arm must give its memory back to this

    levels = tuple(config["levels"])
    details = Path(config["details"])
    trials = []
    for trial in range(config["warmup"] + config["n"]):
        t0 = time.perf_counter_ns()
        warmups, results, after = {}, {}, {}
        try:
            for arm in arm_order(trial, config["arms"]):
                results[arm] = {}
                run_arm(arm, model, codec, set(EOS_IDS), levels, make_pool, warmups=warmups,
                        reference=config.get("reference", False),
                        token_budget=config.get("token_budget"), results=results[arm])
                after[arm] = release()
                # Workspaces (cuBLAS, attention) stay after the first forward; a pool would not fit
                # under half its own size.
                if after[arm] - baseline >= kv_pool["bytes"] // 2:
                    raise RuntimeError(f"{arm} arm left {after[arm] - baseline} bytes allocated")
        except BaseException as e:
            # Keep what finished: every earlier trial, and this trial's completed cohorts.
            trials.append({"trial": trial, "error": repr(e), "warmup_cohorts": warmups,
                           "results": {a: {str(c): r for c, r in v.items()}
                                       for a, v in results.items()}})
            details.write_text(json.dumps({"kv_pool": kv_pool, "trials": trials}))
            raise
        trials.append({"trial": trial, "warmup": trial < config["warmup"],
                       "wall_s": (time.perf_counter_ns() - t0) / 1e9,
                       "warmup_cohorts": warmups, "cuda_allocated_after_arm": after,
                       "results": {a: {str(c): r for c, r in v.items()}
                                   for a, v in results.items()}})
        with open(config["samples"], "a", encoding="utf-8") as out:
            out.write(json.dumps(sample_row(trial, trial < config["warmup"], results)) + "\n")
        details.write_text(json.dumps({"kv_pool": kv_pool, "trials": trials}))


def run(args):
    from scripts import b1_run_support as support

    samples = Path(os.environ["BELLOWS_SAMPLES"])  # set by scripts/measurement.py
    run_dir = samples.parent
    work = run_dir / "work"
    work.mkdir()
    config = work / "sweep.json"
    config.write_text(json.dumps({
        "model_dir": str(args.model_dir), "samples": str(samples),
        "details": str(run_dir / "details.json"), "levels": list(args.levels),
        "arms": list(args.arms), "warmup": args.warmup, "n": args.n}))
    root = Path(__file__).resolve().parents[1]
    evidence = run_dir / "parties" / "sweep"
    process = support.launch_party(root, "bench.sweep:party_entry", [str(config)],
                                   evidence=evidence, backend="mem_efficient", dtype="bf16",
                                   cuda_visible_devices="0")
    support.finish_party(process, evidence, backend="mem_efficient", dtype="bf16")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--levels", type=int, nargs="+", default=list(CONCURRENCY))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--n", type=int, default=5)
    args = parser.parse_args(argv)
    if any(REQUESTS % c for c in args.levels):
        parser.error(f"every level must divide {REQUESTS}")
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
