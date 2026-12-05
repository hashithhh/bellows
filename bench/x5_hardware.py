"""X5 workload. Run through the command in bench/prereg/X5.md."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import time

import torch


WEIGHTS_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
KV_BYTES_PER_TOKEN = 114688
LOAD_SECONDS = 301
THERMAL_SAMPLES = 300
SIZES = (1024, 4096, 8192)
TIMING_WARMUP = 3
TIMING_SAMPLES = 20


def log_row(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


def thermal_reading():
    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=temperature.gpu,clocks.current.sm", "--format=csv,noheader,nounits",
    ], text=True, timeout=5)
    (row,) = csv.reader(output.splitlines())
    temperature, clock_mhz = map(int, row)
    if temperature <= 0 or clock_mhz <= 0:
        raise ValueError(f"missing thermal telemetry: {row!r}")
    return temperature, clock_mhz


def cooldown(path, replicate):
    deadline = time.perf_counter() + 300
    while True:
        temperature, clock_mhz = thermal_reading()
        stamp = time.perf_counter()
        log_row(path, {"replicate": replicate, "phase": "cooldown", "host_s": stamp,
                       "temperature_c": temperature, "sm_clock_mhz": clock_mhz})
        if stamp > deadline:
            raise RuntimeError("X5 did not reach the registered cooldown state")
        if temperature <= 50:
            return temperature
        time.sleep(min(2, deadline - stamp))


def matrices(size):
    options = {"dtype": torch.float16, "device": "cuda"}
    left = torch.full((size, size), 1 / size, **options)
    right = torch.full_like(left, 1 / size)
    return left, right, torch.empty_like(left)


def read_thermal_series(path, replicate, start):
    readings = []
    for tick in range(THERMAL_SAMPLES):
        due = start + tick + 0.5
        time.sleep(max(0, due - time.perf_counter()))
        before = time.perf_counter()
        temperature, clock_mhz = thermal_reading()
        after = time.perf_counter()
        row = {"replicate": replicate, "phase": "load", "target_s": due - start,
               "query_start_s": before - start, "query_end_s": after - start,
               "temperature_c": temperature, "sm_clock_mhz": clock_mhz}
        log_row(path, row)
        if after - due > 0.9:
            raise RuntimeError(f"thermal sample {tick + 1} missed its registered tick")
        readings.append(row)
    return readings


def sustained_load(path, replicate):
    left, right, output = matrices(8192)
    torch.cuda.synchronize()
    with ThreadPoolExecutor(max_workers=1) as pool:
        start = time.perf_counter()
        future = pool.submit(read_thermal_series, path, replicate, start)
        while time.perf_counter() - start < LOAD_SECONDS:
            torch.mm(left, right, out=output)
            torch.cuda.synchronize()
            if future.done():
                future.result()
        return future.result()


def settlement(readings):
    clocks = [row["sm_clock_mhz"] for row in readings]
    reference = median(clocks[-60:])
    first = 29
    for end in range(29, len(clocks)):
        if abs(median(clocks[end - 29:end + 1]) - reference) > 0.05 * reference:
            first = end + 1
    return reference, readings[first]["query_end_s"] if first < len(readings) else None


def measure_timing(path, replicate, size):
    left, right, output = matrices(size)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    samples = []
    for i in range(TIMING_WARMUP + TIMING_SAMPLES):
        torch.cuda.synchronize()
        start_ns = time.perf_counter_ns()
        start_event.record()
        torch.mm(left, right, out=output)
        end_event.record()
        end_event.synchronize()
        end_ns = time.perf_counter_ns()
        event_ms = start_event.elapsed_time(end_event)
        wall_ms = (end_ns - start_ns) / 1_000_000
        row = {"replicate": replicate, "size": size, "index": i, "warmup": i < TIMING_WARMUP,
               "host_start_ns": start_ns, "host_end_ns": end_ns, "event_ms": event_ms,
               "host_ms": wall_ms, "host_minus_event_ms": wall_ms - event_ms}
        log_row(path, row)
        if not math.isfinite(event_ms) or event_ms <= 0 or wall_ms <= 0:
            raise RuntimeError(f"unusable timing at size {size}, observation {i}")
        if not row["warmup"]:
            samples.append(row)
    return samples


def measure_model(path, replicate, snapshot):
    from transformers import Qwen3ForCausalLM

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    before, total = torch.cuda.mem_get_info()
    log_row(path, {"replicate": replicate, "before_free_bytes": before, "total_bytes": total})
    model = Qwen3ForCausalLM.from_pretrained(snapshot, dtype=torch.bfloat16, local_files_only=True).to("cuda")
    torch.cuda.synchronize()
    after, total_after = torch.cuda.mem_get_info()
    row = {
        "replicate": replicate, "before_free_bytes": before, "after_free_bytes": after,
        "total_bytes": total_after, "weight_footprint_bytes": before - after,
        "torch_allocated_bytes": torch.cuda.memory_allocated(),
        "torch_reserved_bytes": torch.cuda.memory_reserved(), "kv_token_upper_bound": after // KV_BYTES_PER_TOKEN,
    }
    log_row(path, row)
    if total != total_after or before <= after or any(
        p.device.type != "cuda" or (p.is_floating_point() and p.dtype != torch.bfloat16)
        for p in model.parameters()
    ):
        raise RuntimeError("unexpected CUDA memory or non-BF16 model placement")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    if "BELLOWS_SAMPLES" not in os.environ:
        parser.error("start this workload through scripts/measurement.py under the GPU lock")
    raw = Path(os.environ["BELLOWS_SAMPLES"])
    with (args.snapshot / "model.safetensors").open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    if digest != WEIGHTS_SHA256:
        raise ValueError("local Qwen checkpoint does not match the registered SHA-256")

    thermal, timing, memory = (raw.with_name(f"x5-{part}.jsonl") for part in ("thermal", "timing", "vram"))
    details = []
    for replicate in (1, 2):
        print(f"X5 replicate {replicate}: cooldown and sustained load", flush=True)
        initial_temp = cooldown(thermal, replicate)
        readings = sustained_load(thermal, replicate)
        reference, settled_s = settlement(readings)
        metrics = {key: [row[key] for row in readings] for key in ("temperature_c", "sm_clock_mhz")}
        print(f"X5 replicate {replicate}: paired timing and model load", flush=True)
        for size in SIZES:
            timings = measure_timing(timing, replicate, size)
            for key in ("event_ms", "host_ms", "host_minus_event_ms"):
                metrics[f"mm_{size}_{key}"] = [row[key] for row in timings]
        ram = measure_model(memory, replicate, args.snapshot)
        metrics.update({key: value for key, value in ram.items() if key != "replicate"})
        log_row(raw, {"replicate": replicate, "warmup": False, "metrics": metrics})
        details.append({"replicate": replicate, "initial_temperature_c": initial_temp,
                        "reference_sm_mhz": reference, "settled_s": settled_s})

    times = [entry["settled_s"] for entry in details]
    candidate = math.ceil(max(times) / 10) * 10 if all(t is not None for t in times) else None
    with raw.with_name("details.json").open("x", encoding="utf-8") as destination:
        json.dump({"model_sha256": digest, "thermal_replicates": details, "warmup_candidate_s": candidate},
                  destination, indent=2, allow_nan=False)
        destination.write("\n")


if __name__ == "__main__":
    main()
