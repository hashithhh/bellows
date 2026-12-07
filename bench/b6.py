"""B6: where the time goes, from a PyTorch profiler trace (bench/prereg/DRAFT-B6.md, unsigned).

The continuous arm at closed-loop concurrency 16 (bench/sweep.py's workload). One unprofiled
warm-up cohort, then one profiled cohort per measured row. The profiler is started and stopped
on the engine thread (BatchEngine.run_on_engine_thread): torch.profiler records host ranges only
on the thread that started it.

Attribution. The batch engine marks `bellows.schedule`, `bellows.forward.{prefill,decode,mixed}`
and `bellows.sample` on its thread. Each GPU kernel, memcpy or memset carries the correlation id of
the host runtime call that launched it; the kernel belongs to the innermost bellows range that
contains that launch on the same thread, else "unattributed". Per category we report the union
of its device intervals (overlaps counted once), the union over all device work, and host time
per range. Categories are never added up to explain wall time: device and host run concurrently.
"""

import argparse
import json
import os
from pathlib import Path
import sys

from bench import sweep

LEVEL = 16
STOP_TIMEOUT_S = 900
DEVICE_CATS = ("kernel", "gpu_memcpy", "gpu_memset")


def union_us(intervals):
    """Total length covered by [start, end) intervals, overlaps counted once."""
    total, end = 0.0, None
    for a, b in sorted(intervals):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


def breakdown(events):
    """Chrome-trace events -> {"device_ms": {category: union}, "host_ms": {range: sum}, ...}."""
    def complete(e):
        return e.get("ph") == "X" and "dur" in e and "ts" in e

    ranges = [e for e in events if complete(e) and e.get("cat") == "user_annotation"
              and str(e.get("name", "")).startswith("bellows.")]
    launches = {e["args"]["correlation"]: e for e in events
                if complete(e) and e.get("cat") == "cuda_runtime"
                and "correlation" in e.get("args", {})}
    device = [e for e in events if complete(e) and e.get("cat") in DEVICE_CATS]

    def owner(launch):
        inside = [r for r in ranges if r.get("tid") == launch.get("tid")
                  and r["ts"] <= launch["ts"] <= r["ts"] + r["dur"]]
        return min(inside, key=lambda r: r["dur"])["name"] if inside else "unattributed"

    by_category = {}
    for e in device:
        launch = launches.get(e.get("args", {}).get("correlation"))
        category = owner(launch) if launch is not None else "unattributed"
        by_category.setdefault(category, []).append((e["ts"], e["ts"] + e["dur"]))
    host = {}
    for r in ranges:
        host[r["name"]] = host.get(r["name"], 0.0) + r["dur"]
    every = [iv for ivs in by_category.values() for iv in ivs]
    return {
        "device_ms": {k: union_us(v) / 1e3 for k, v in sorted(by_category.items())},
        "device_union_ms": union_us(every) / 1e3,
        "host_ms": {k: v / 1e3 for k, v in sorted(host.items())},
        "host_range_counts": {k: sum(1 for r in ranges if r["name"] == k) for k in host},
        "device_events": len(device),
    }


RANGES = ("bellows.schedule", "bellows.forward.prefill", "bellows.forward.decode",
          "bellows.forward.mixed", "bellows.sample")


def sample_row(b, elapsed_ms):
    """Same metric names in every row (measurement.py requires it): absent categories are 0."""
    union = b["device_union_ms"]
    if union <= 0:
        raise ValueError("no device activity to take fractions of")
    m = {"elapsed_ms": elapsed_ms, "device_union_ms": union}
    for k in RANGES + ("unattributed",):
        v = b["device_ms"].get(k, 0.0)
        m[f"device_{k}_ms"] = v
        m[f"device_{k}_fraction"] = v / union
    for k in RANGES:
        m[f"host_{k}_ms"] = b["host_ms"].get(k, 0.0)
    return {"warmup": False, "metrics": m}


def profiled_cohort(engine, url, trace_path, *, cuda):
    """One cohort with the profiler on the engine thread; returns (breakdown, elapsed_ms)."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
    prof = profile(activities=activities, record_shapes=False, with_stack=False,
                   profile_memory=False)

    def start():
        if cuda:
            torch.cuda.synchronize()
        prof.__enter__()

    def stop():
        if cuda:
            torch.cuda.synchronize()
        prof.__exit__(None, None, None)

    engine.run_on_engine_thread(start)
    result = sweep.cohort(url, LEVEL)
    # Stopping processes every CUDA activity record of the cohort: the 2026-12-07 GPU dry run
    # took over 60 s for one 64-request cohort, so this waits up to STOP_TIMEOUT_S.
    engine.run_on_engine_thread(stop, timeout=STOP_TIMEOUT_S)
    prof.export_chrome_trace(str(trace_path))
    events = json.loads(Path(trace_path).read_text())["traceEvents"]
    b = breakdown(events)
    names = set(b["host_ms"])
    if not {"bellows.schedule", "bellows.sample"} <= names or not any(
            n.startswith("bellows.forward.") for n in names):
        raise RuntimeError(f"trace lacks the engine's host ranges: {sorted(names)}")
    if cuda and b["device_events"] == 0:
        raise RuntimeError("trace has no CUDA activity")
    return b, result["elapsed_s"] * 1e3


def party_entry(arguments):
    import torch

    from bellows.kv.allocator import KVPool
    from bellows.model import qwen3
    from bench.b9 import serve
    from scripts.b1_gpu import EOS_IDS, Codec

    config = json.loads(Path(arguments[0]).read_text())
    codec = Codec(config["model_dir"])
    if tuple(codec.encode(sweep.PROMPT)) != sweep.PROMPT_IDS:
        raise RuntimeError("B6 prompt does not tokenise as registered")
    model = qwen3.load(config["model_dir"], dtype=torch.bfloat16, device="cuda")
    pool = KVPool(model.config, sweep.BLOCKS, block_size=sweep.BLOCK_SIZE, dtype=model.dtype,
                  device="cuda")
    engine = sweep.build_engine("continuous", model, pool, set(EOS_IDS))
    engine.start()
    url, server, thread, sock = serve(engine, codec)
    traces = Path(config["traces"])
    traces.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        sweep.cohort(url, LEVEL)  # unprofiled warm-up
        for i in range(config["n"]):
            b, elapsed_ms = profiled_cohort(engine, url, traces / f"cohort-{i}.json", cuda=True)
            rows.append({"cohort": i, "elapsed_ms": elapsed_ms, **b})
            with open(config["samples"], "a", encoding="utf-8") as out:
                out.write(json.dumps(sample_row(b, elapsed_ms)) + "\n")
    finally:
        server.should_exit = True
        thread.join(30)
        sock.close()
        engine.stop()
    Path(config["details"]).write_text(json.dumps({"cohorts": rows}, indent=1))


def run(args):
    from scripts import b1_run_support as support

    samples = Path(os.environ["BELLOWS_SAMPLES"])  # set by scripts/measurement.py
    run_dir = samples.parent
    work = run_dir / "work"
    work.mkdir()
    config = work / "b6.json"
    config.write_text(json.dumps({"model_dir": str(args.model_dir), "samples": str(samples),
                                  "details": str(run_dir / "details.json"),
                                  "traces": str(run_dir / "profiles"), "n": args.n}))
    root = Path(__file__).resolve().parents[1]
    evidence = run_dir / "parties" / "B6"
    process = support.launch_party(root, "bench.b6:party_entry", [str(config)],
                                   evidence=evidence, backend="mem_efficient", dtype="bf16",
                                   cuda_visible_devices="0")
    support.finish_party(process, evidence, backend="mem_efficient", dtype="bf16")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--n", type=int, default=5)
    args = parser.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
