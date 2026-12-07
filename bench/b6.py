"""B6: where the time goes, from a PyTorch profiler trace (bench/prereg/B6.md).

The continuous arm at closed-loop concurrency 16 (bench/sweep.py's workload). One unprofiled
warm-up cohort, then one profiled cohort per measured row. The profiler is entered and left on the
engine thread, in its `on_step` hook: torch.profiler records host ranges only on the thread that
started it, and the hook makes the window exactly 32 steps.

Attribution. The batch engine marks `bellows.schedule`, `bellows.forward.{prefill,decode,mixed}`
and `bellows.sample`; inside a forward, each request's own work (KV gather, attention, KV write)
is marked `bellows.seq.{prefill,decode}` while profiling. Each GPU kernel, memcpy or memset
carries the correlation id of the runtime or driver call that launched it; the kernel belongs to
the innermost bellows range around that launch on the same thread (`category`), else
"unattributed". Per category we report the union of its device intervals (overlaps counted once),
the union over all device work, host time per range and the scheduler's self time. Categories are
never added up to explain wall time: device and host run concurrently.
"""

import argparse
import bisect
import json
import os
from pathlib import Path
import sys
import time

from bench import sweep

LEVEL = 16
WINDOW_STEPS = 32           # registered: bench/prereg/B6.md
STOP_TIMEOUT_S = 900
DEVICE_CATS = ("kernel", "gpu_memcpy", "gpu_memset")
# Host calls that launch device work; their correlation id is on the kernel. The 2026-12-07 dry
# run had 6,108 kernels correlated only through cuda_driver (review of PR 3).
LAUNCH_CATS = ("cuda_runtime", "cuda_driver")
CATEGORIES = ("schedule", "prefill", "decode", "mixed", "sample", "unattributed")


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


def category(range_name):
    """Innermost bellows range -> B6 category. `bellows.seq.<role>` is one request's own work
    (qwen3._role_range); outside those, a forward's ops are shared by its batch, so a mixed
    step's shared ops are `mixed` and a pure step's are its one role."""
    if range_name is None:
        return "unattributed"
    kind, _, role = range_name.removeprefix("bellows.").partition(".")
    if kind in ("seq", "forward"):
        return role
    return kind                                     # schedule, sample


def innermost_ranges(ranges, launches):
    """{correlation: innermost bellows range name containing that launch on its thread}.
    Ranges on one thread nest (record_function), so a sweep with a stack finds it."""
    owners = {}
    by_tid = {}
    for r in ranges:
        by_tid.setdefault(r.get("tid"), [[], []])[0].append(r)
    for corr, e in launches.items():
        by_tid.setdefault(e.get("tid"), [[], []])[1].append((e["ts"], corr))
    for rs, ls in by_tid.values():
        rs.sort(key=lambda r: (r["ts"], -r["dur"]))
        ls.sort()
        stack, i = [], 0
        for ts, corr in ls:
            while i < len(rs) and rs[i]["ts"] <= ts:
                stack.append(rs[i])
                i += 1
            while stack and stack[-1]["ts"] + stack[-1]["dur"] < ts:
                stack.pop()
            owners[corr] = stack[-1]["name"] if stack else None
    return owners


def self_us(outer, events_by_tid):
    """outer's duration minus the union of everything nested in it on its thread (B6: scheduler
    self time, excluding nested work)."""
    starts, events = events_by_tid.get(outer.get("tid"), ([], []))
    a, b = outer["ts"], outer["ts"] + outer["dur"]
    lo, hi = bisect.bisect_left(starts, a), bisect.bisect_right(starts, b)
    inner = [(max(e["ts"], a), min(e["ts"] + e["dur"], b)) for e in events[lo:hi]
             if e is not outer and e["ts"] + e["dur"] <= b + 1e-9]
    return outer["dur"] - union_us([iv for iv in inner if iv[1] > iv[0]])


def breakdown(events):
    """Chrome-trace events -> per-category device unions, host range times, scheduler self time."""
    def complete(e):
        return e.get("ph") == "X" and "dur" in e and "ts" in e

    xs = [e for e in events if complete(e)]
    ranges = [e for e in xs if e.get("cat") == "user_annotation"
              and str(e.get("name", "")).startswith("bellows.")]
    launches = {e["args"]["correlation"]: e for e in xs
                if e.get("cat") in LAUNCH_CATS and "correlation" in e.get("args", {})}
    device = [e for e in xs if e.get("cat") in DEVICE_CATS]
    owners = innermost_ranges(ranges, launches)

    by_category, correlated = {}, 0
    for e in device:
        corr = e.get("args", {}).get("correlation")
        if corr in launches:
            correlated += 1
        by_category.setdefault(category(owners.get(corr)), []).append((e["ts"], e["ts"] + e["dur"]))
    host, counts = {}, {}
    for r in ranges:
        host[r["name"]] = host.get(r["name"], 0.0) + r["dur"]
        counts[r["name"]] = counts.get(r["name"], 0) + 1
    host_events = {}
    for e in xs:
        if e.get("cat") not in DEVICE_CATS:
            host_events.setdefault(e.get("tid"), []).append(e)
    events_by_tid = {}
    for tid, es in host_events.items():
        es.sort(key=lambda e: e["ts"])
        events_by_tid[tid] = ([e["ts"] for e in es], es)
    schedule_self = sum(self_us(r, events_by_tid) for r in ranges
                        if r["name"] == "bellows.schedule")
    every = [iv for ivs in by_category.values() for iv in ivs]
    return {
        "device_ms": {k: union_us(v) / 1e3 for k, v in sorted(by_category.items())},
        "device_union_ms": union_us(every) / 1e3,
        "host_ms": {k: v / 1e3 for k, v in sorted(host.items())},
        "host_range_counts": counts,
        "host_schedule_self_ms": schedule_self / 1e3,
        "device_events": len(device),
        "device_events_correlated": correlated,
    }


def sample_row(b, elapsed_ms):
    """Same metric names in every row (measurement.py requires it): absent categories are 0."""
    union = b["device_union_ms"]
    if union <= 0:
        raise ValueError("no device activity to take fractions of")
    m = {"elapsed_ms": elapsed_ms, "device_union_ms": union,
         "host_schedule_self_ms": b["host_schedule_self_ms"]}
    for k in CATEGORIES:
        v = b["device_ms"].get(k, 0.0)
        m[f"device_{k}_ms"] = v
        m[f"device_{k}_fraction"] = v / union
    for k in ("bellows.schedule", "bellows.forward.prefill", "bellows.forward.decode",
              "bellows.forward.mixed", "bellows.sample"):
        m[f"host_{k}_ms"] = b["host_ms"].get(k, 0.0)
    return {"warmup": False, "metrics": m}


def profiled_cohort(engine, url, trace_path, *, cuda, window=None, full=None):
    """One cohort; the profiler covers exactly `window` engine steps, entered at the first step
    boundary with `full` requests running and left `window` steps later. Both happen in the
    engine's own `on_step` hook, on its thread, at the end of a step: no step can slip in, and a
    window whose last step drains the cohort still closes. The hook is installed and removed on
    the engine thread too. Returns (breakdown, {"steps", "first_step", "ms"}).

    Not the whole cohort: on 2026-12-07 one profiled 64-request cohort wrote a 4.5 GB trace whose
    analysis took 11 GB of the laptop's 14 GB and was OOM-killed (kernel log, 22:14 IST).
    """
    import threading

    import torch
    from torch.profiler import ProfilerActivity, profile

    window = WINDOW_STEPS if window is None else window
    full = LEVEL if full is None else full
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
    prof = profile(activities=activities, record_shapes=False, with_stack=False,
                   profile_memory=False)
    seen = {}

    def hook(eng):
        steps = eng.stats["steps"]
        if "first_step" not in seen:
            if len(eng.scheduler.running) < full:
                return
            if cuda:
                torch.cuda.synchronize()
            prof.__enter__()
            seen["first_step"], seen["t0"] = steps, time.perf_counter_ns()
        elif steps - seen["first_step"] == window:
            if cuda:
                torch.cuda.synchronize()
            seen["steps"] = steps - seen["first_step"]
            seen["ms"] = (time.perf_counter_ns() - seen["t0"]) / 1e6
            eng.on_step = None
            prof.__exit__(None, None, None)

    box = {}

    def client():
        try:
            box["r"] = sweep.cohort(url, LEVEL)
        except BaseException as e:  # noqa: BLE001 - reported below
            box["error"] = e

    def install():
        engine.on_step_error = None
        engine.on_step = hook

    def remove():
        engine.on_step = None

    engine.run_on_engine_thread(install)
    thread = threading.Thread(target=client)
    thread.start()
    thread.join()
    engine.run_on_engine_thread(remove)     # after any hook call already in progress
    if "first_step" in seen and "steps" not in seen:
        engine.run_on_engine_thread(lambda: prof.__exit__(None, None, None),
                                    timeout=STOP_TIMEOUT_S)
        raise RuntimeError("cohort ended inside the profiling window")
    if engine.on_step_error is not None:
        raise RuntimeError(f"profiler hook failed: {engine.on_step_error!r}")
    if "error" in box:
        raise RuntimeError(f"cohort failed: {box['error']!r}")
    if "first_step" not in seen:
        raise RuntimeError(f"never saw {full} running requests")
    prof.export_chrome_trace(str(trace_path))
    events = json.loads(Path(trace_path).read_text())["traceEvents"]
    b = breakdown(events)
    names = set(b["host_ms"])
    if not {"bellows.schedule", "bellows.sample"} <= names or not any(
            n.startswith("bellows.forward.") for n in names):
        raise RuntimeError(f"trace lacks the engine's host ranges: {sorted(names)}")
    if cuda and (b["device_events"] == 0 or b["device_events_correlated"] == 0):
        raise RuntimeError("trace has no CUDA activity correlated to a launch")
    return b, {k: seen[k] for k in ("steps", "first_step", "ms")}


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
    details = Path(config["details"])
    rows, out = [], {"complete": False}

    def save():   # after every cohort, so a later failure keeps the finished ones
        details.write_text(json.dumps({**out, "cohorts": rows}, indent=1))

    try:
        out["warmup"] = sweep.cohort(url, LEVEL)  # unprofiled warm-up
        save()                                    # on disk before any profiling
        for i in range(config["n"]):
            b, window = profiled_cohort(engine, url, traces / f"cohort-{i}.json", cuda=True)
            rows.append({"cohort": i, "window": window, **b})
            with open(config["samples"], "a", encoding="utf-8") as f:
                f.write(json.dumps(sample_row(b, window["ms"])) + "\n")
            save()
        out["complete"] = True
    except BaseException as e:
        out["error"] = repr(e)
        raise
    finally:
        server.should_exit = True
        thread.join(30)
        sock.close()
        engine.stop()
        save()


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
