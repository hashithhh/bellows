"""B4: TTFT under sustained offered load (bench/prereg/B4.md).

The continuous arm of bench/sweep.py behind one server. For each rate in RATES (ascending), one
warm-up cohort (seed WARMUP_SEED) and one measured cohort per seed in SEEDS, each REQUESTS
requests on a clocked Poisson schedule (bench/load.poisson: absolute deadlines from cumulative
`random.Random(seed).expovariate(rate)` gaps, first request at zero). Every cohort drains fully
before the next starts. TTFT counts from the actual send, so server queueing is inside it; the
send's lateness against its schedule is kept so the offered load can be checked.

One sample row per seed holds every rate's TTFT p50/p95 and lateness p95 (measurement.py takes
the p50/p95 of those across rows); details.json keeps every observation, which is what the
DRAFT's pooled p50/p95 over 320 TTFTs per rate is computed from.
"""

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import time

from bench import sweep

RATES = (2.0, 4.0, 8.0)          # arrivals per second
WARMUP_SEED, SEEDS = 99, (100, 101, 102, 103, 104)
REQUESTS = 64
MAX_OUTSTANDING = 64


async def _cohort(base_url, workload, rate, seed, count):
    import httpx

    from bench.load import poisson

    limits = httpx.Limits(max_connections=MAX_OUTSTANDING,
                          max_keepalive_connections=MAX_OUTSTANDING)
    async with httpx.AsyncClient(base_url=base_url, timeout=sweep.DEADLINE_S,
                                 limits=limits) as client:
        if (await client.get("/health")).status_code != 200:
            raise RuntimeError("server not healthy")
        return await poisson(client, workload, count=count, rate=rate, seed=seed)


def cohort(base_url, rate, seed, *, count=None, steps=None, sync=None):
    """steps: the engine's per-step (perf_counter_ns, queue depth, running) list (party_entry's
    on_step hook). The cohort keeps the observations from its first send until `sync()` returns:
    sync runs a no-op on the engine thread, so every step of this cohort, including the last one
    whose hook runs after its Done went out, has been recorded by then."""
    from bench.load import Workload

    workload = Workload(sweep.PROMPT, tuple(sweep.PROMPT_IDS), sweep.OUTPUT_TOKENS,
                        timeout_s=sweep.DEADLINE_S)
    samples = asyncio.run(_cohort(base_url, workload, rate, seed,
                                  REQUESTS if count is None else count))
    summary = sweep.summarize_cohort(samples, workload.output_tokens)
    lateness = [(s.send_ns - s.scheduled_ns) / 1e6 for s in samples]
    # How many requests were in flight when each one was sent: the load the server really saw.
    spans = [(s.send_ns, s.done_ns) for s in samples]
    outstanding = [sum(1 for a, b in spans if a <= t < b) for t, _ in spans]
    # summary["records"] keeps each request's scheduled and actual send, token and EOF times.
    summary.update(rate=rate, seed=seed, lateness_ms=lateness,
                   lateness_p50_ms=sweep.percentile(lateness, 0.50),
                   lateness_p95_ms=sweep.percentile(lateness, 0.95),
                   outstanding_at_send=outstanding, max_outstanding=max(outstanding))
    if steps is not None:
        if sync is not None:
            sync()
        t0, t1 = min(s.send_ns for s in samples), time.perf_counter_ns()
        seen = [o for o in list(steps) if t0 <= o[0] <= t1]
        depth = [d for _, d, _ in seen]
        summary.update(queue_depth_steps=seen,
                       queue_depth_p50=sweep.percentile(depth, 0.50) if depth else None,
                       queue_depth_p95=sweep.percentile(depth, 0.95) if depth else None,
                       queue_depth_max=max(depth) if depth else None)
    return summary


def campaign(url, rates=RATES, seeds=SEEDS, warmup_seed=WARMUP_SEED, count=None,
             on_cohort=None, steps=None, sync=None):
    """Returns ({rate: warm-up summary}, [{rate: summary} per seed]), rates in ascending order.
    on_cohort(warmups, rows) runs after every completed cohort, so a failure later in the campaign
    leaves the finished cohorts' records on disk."""
    warmups, rows = {}, [{} for _ in seeds]
    for rate in sorted(rates):
        warmups[rate] = cohort(url, rate, warmup_seed, count=count, steps=steps, sync=sync)
        for record in warmups[rate]["records"]:
            record["warmup"] = True
        if on_cohort:
            on_cohort(warmups, rows)
        for i, seed in enumerate(seeds):
            rows[i][rate] = cohort(url, rate, seed, count=count, steps=steps, sync=sync)
            if on_cohort:
                on_cohort(warmups, rows)
    return warmups, rows


def sample_row(results):
    metrics = {}
    for rate, r in results.items():
        key = f"r{rate:g}"
        metrics[f"{key}_ttft_p50_ms"] = r["ttft_p50_ms"]
        metrics[f"{key}_ttft_p95_ms"] = r["ttft_p95_ms"]
        metrics[f"{key}_lateness_p50_ms"] = r["lateness_p50_ms"]
        metrics[f"{key}_lateness_p95_ms"] = r["lateness_p95_ms"]
    return {"warmup": False, "metrics": metrics}


def pooled(rows):
    """The DRAFT's ledger statistic: p50/p95 over every measured TTFT at a rate."""
    out = {}
    for rate in rows[0]:
        ttft = [t for row in rows for t in row[rate]["ttft_ms"]]
        out[f"{rate:g}"] = {"n": len(ttft), "ttft_p50_ms": sweep.percentile(ttft, 0.50),
                            "ttft_p95_ms": sweep.percentile(ttft, 0.95)}
    return out


def party_entry(arguments):
    import torch

    from bellows.kv.allocator import KVPool
    from bellows.model import qwen3
    from bench.b9 import serve
    from scripts.b1_gpu import EOS_IDS, Codec

    config = json.loads(Path(arguments[0]).read_text())
    codec = Codec(config["model_dir"])
    if tuple(codec.encode(sweep.PROMPT)) != sweep.PROMPT_IDS:
        raise RuntimeError("B4 prompt does not tokenise as registered")
    model = qwen3.load(config["model_dir"], dtype=torch.bfloat16, device="cuda")
    pool = KVPool(model.config, sweep.BLOCKS, block_size=sweep.BLOCK_SIZE, dtype=model.dtype,
                  device="cuda")
    engine = sweep.build_engine("continuous", model, pool, set(EOS_IDS))
    engine.start()
    steps = []

    def record_queue(eng):   # on the engine thread, at the end of every step: an append
        steps.append((time.perf_counter_ns(), eng.queue_depth(), len(eng.scheduler.running)))

    engine.run_on_engine_thread(lambda: setattr(engine, "on_step", record_queue))
    url, server, thread, sock = serve(engine, codec)
    details = Path(config["details"])

    def save(warmups, rows, **extra):
        details.write_text(json.dumps({
            **extra, "engine_stats": dict(engine.stats),
            "warmups": {f"{r:g}": v for r, v in warmups.items()},
            "rows": [{f"{r:g}": v for r, v in row.items()} for row in rows]}))

    progress = {}

    def on_cohort(warmups, rows):
        progress.update(warmups=warmups, rows=rows)
        save(warmups, rows, complete=False)

    try:
        warmups, rows = campaign(url, rates=tuple(config["rates"]), on_cohort=on_cohort,
                                 steps=steps,
                                 sync=lambda: engine.run_on_engine_thread(lambda: None))
        if engine.on_step_error is not None:
            raise RuntimeError(f"queue-depth hook failed: {engine.on_step_error!r}")
    except BaseException as e:
        save(progress.get("warmups", {}), progress.get("rows", []), complete=False,
             error=repr(e))
        raise
    finally:
        server.should_exit = True
        thread.join(30)
        sock.close()
        engine.stop()
    with open(config["samples"], "a", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(sample_row(row)) + "\n")
    save(warmups, rows, complete=True, pooled=pooled(rows))


def run(args):
    from scripts import b1_run_support as support

    samples = Path(os.environ["BELLOWS_SAMPLES"])  # set by scripts/measurement.py
    run_dir = samples.parent
    work = run_dir / "work"
    work.mkdir()
    config = work / "b4.json"
    config.write_text(json.dumps({"model_dir": str(args.model_dir), "samples": str(samples),
                                  "details": str(run_dir / "details.json"),
                                  "rates": list(args.rates)}))
    root = Path(__file__).resolve().parents[1]
    evidence = run_dir / "parties" / "B4"
    process = support.launch_party(root, "bench.b4:party_entry", [str(config)],
                                   evidence=evidence, backend="mem_efficient", dtype="bf16",
                                   cuda_visible_devices="0")
    support.finish_party(process, evidence, backend="mem_efficient", dtype="bf16")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--rates", type=float, nargs="+", default=list(RATES))
    args = parser.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
