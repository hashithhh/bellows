"""Run a preregistered workload under scripts/with_gpu_lock.sh.

The child owns server startup, requests, route-specific validity checks, and
shutdown. It appends one JSON object per observation to BELLOWS_SAMPLES. Each
row contains a bool `warmup` and a `metrics` map from names with units to
numbers or lists of numbers. Report a failure by exiting nonzero. Partial
sample files and the child log are kept even if the attempt is invalid.
"""

import argparse
from contextlib import contextmanager
import csv
import fcntl
import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
import platform
import re
import subprocess
import sys
import threading
import time


LOCK_PATH = Path("/tmp/bellows-gpu.lock")
GPU_FIELDS = (
    "name,driver_version,temperature.gpu,clocks.current.graphics,"
    "clocks.current.sm,clocks.current.memory,enforced.power.limit"
)
PROCESS_FIELDS = "pid,process_name,used_gpu_memory"
POWER_SAMPLE_FIELDS = "timestamp,enforced.power.limit,power.draw.instant"
POWER_SAMPLE_INTERVAL_MS = 500


def require_gpu_lock():
    lock = LOCK_PATH.stat()
    fd = os.fstat(9)
    if (lock.st_dev, lock.st_ino) != (fd.st_dev, fd.st_ino):
        raise RuntimeError("fd 9 must refer to /tmp/bellows-gpu.lock")
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)


def command_output(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=15).stdout


def ac_online(supplies=Path("/sys/class/power_supply")):
    states = [
        (supply / "online").read_text().strip()
        for supply in supplies.iterdir()
        if (supply / "type").read_text().strip() == "Mains"
    ]
    if not states or any(state not in {"0", "1"} for state in states):
        raise ValueError("AC state unavailable from sysfs Mains supply")
    return "1" in states


def capture_environment(query=command_output, supplies=Path("/sys/class/power_supply")):
    gpu_rows = list(csv.reader(query(
        "nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits"
    ).splitlines(), skipinitialspace=True))
    if len(gpu_rows) != 1:
        raise ValueError(f"expected exactly one GPU, got {len(gpu_rows)}")
    name, driver, temperature, graphics, sm, memory, limit = gpu_rows[0]
    process_rows = csv.reader(query(
        "nvidia-smi", f"--query-compute-apps={PROCESS_FIELDS}", "--format=csv,noheader,nounits"
    ).splitlines(), skipinitialspace=True)
    processes = [
        {"pid": int(pid), "name": process_name, "gpu_memory_mib": used_memory}
        for pid, process_name, used_memory in process_rows
    ]
    if not name or not driver:
        raise ValueError("GPU name or driver is unavailable")
    return {
        "gpu_name": name,
        "driver_version": driver,
        "temperature_c": int(temperature),
        "clocks_mhz": {"graphics": int(graphics), "sm": int(sm), "memory": int(memory)},
        "power_limit_w": float(limit),
        "ac_online": ac_online(supplies),
        "other_gpu_processes": processes,
    }


def environment_errors(snapshot, expected_power_w):
    errors = []
    if snapshot["ac_online"] is not True:
        errors.append("AC offline")
    if snapshot["power_limit_w"] != expected_power_w:
        errors.append(f"current power limit differs from {expected_power_w:g} W")
    if snapshot["other_gpu_processes"]:
        errors.append("other GPU compute processes present")
    return errors


def dynamic_boost_active(run=subprocess.run):
    # nvidia-powerd raises the enforced limit only under load (seen 60 -> 75 W on
    # 2026-12-05), so idle start/end snapshots cannot catch it on their own.
    result = run(["systemctl", "is-active", "nvidia-powerd"], capture_output=True, text=True, timeout=15)
    state, code, stderr = result.stdout.strip(), result.returncode, result.stderr.strip()
    if (state, code) == ("active", 0) and not stderr:
        return True
    # systemctl reports a stopped unit with exit 3. Anything else, including a
    # query that failed while printing "inactive", must not read as "Boost off".
    if state in {"inactive", "failed"} and code == 3 and not stderr:
        return False
    raise ValueError(f"nvidia-powerd state is indeterminate: {state!r}, exit {code}, stderr {stderr!r}")


NVSMI_TIME = "%Y/%m/%d %H:%M:%S.%f"


def parse_power_sample(line):
    fields = next(csv.reader([line], skipinitialspace=True), [])
    if len(fields) != 3:
        raise ValueError(f"unreadable in-run power sample: {line!r}")
    try:
        stamp = datetime.strptime(fields[0], NVSMI_TIME)
        limit, draw = float(fields[1]), float(fields[2])
    except ValueError:
        raise ValueError(f"unreadable in-run power sample: {line!r}") from None
    if not (math.isfinite(limit) and math.isfinite(draw)):
        raise ValueError(f"unreadable in-run power sample: {line!r}")
    return stamp, limit


def complete_lines(path):
    # The sampler may be mid-write; only newline-terminated rows are final.
    return path.read_text().split("\n")[:-1]


def boost_activated_since(t_mono, run=subprocess.run):
    # systemd stamps unit transitions on CLOCK_MONOTONIC, the clock behind
    # time.monotonic on Linux, so a Boost start-and-stop inside the run shows
    # up even when both state probes read "inactive".
    result = run(["systemctl", "show", "nvidia-powerd", "-p", "ActiveEnterTimestampMonotonic", "--value"],
                 capture_output=True, text=True, timeout=15)
    value = result.stdout.strip()
    if result.returncode != 0 or not value.isdigit():
        raise ValueError(f"nvidia-powerd activation time is indeterminate: {value!r}, exit {result.returncode}")
    return int(value) > t_mono * 1_000_000


@contextmanager
def power_sampler(path, window, interval_ms=POWER_SAMPLE_INTERVAL_MS, ready_timeout_s=10,
                  clock=time.monotonic, sleep=time.sleep, poll_s=0.02):
    """Sample the enforced limit around the workload and fill window with what was seen.

    window["observed"] holds [monotonic time, row count] each time the row count
    grew; only the watcher thread writes it, so every entry is a distinct row.
    Coverage is judged from those times, not from nvidia-smi's wall stamps (a
    clock step) or from row totals (rows that arrive in a burst).
    """
    observed = window.setdefault("observed", [])
    stop = threading.Event()

    def watch():
        seen = 0
        while not stop.is_set():
            count = len(complete_lines(path))
            if count > seen:
                observed.append([clock(), count])
                seen = count
            sleep(poll_s)

    with path.open("x") as file, path.with_suffix(".err").open("x") as errors:
        sampler = subprocess.Popen(
            ["nvidia-smi", f"--query-gpu={POWER_SAMPLE_FIELDS}", "--format=csv,noheader,nounits",
             f"--loop-ms={interval_ms}"],
            stdout=file, stderr=errors,
        )
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            # Start the workload only after one complete, valid sample, or the
            # opening of the run would go unwatched.
            deadline = clock() + ready_timeout_s
            while not observed:
                if sampler.poll() is not None:
                    raise RuntimeError(f"power sampler exited early (status {sampler.returncode})"
                                       if complete_lines(path) else
                                       "power sampler produced no sample before the workload")
                if clock() > deadline:
                    raise RuntimeError("power sampler produced no sample before the workload")
                sleep(poll_s)
            parse_power_sample(complete_lines(path)[0])
            window["start_s"] = clock()
            yield
            window["end_s"] = clock()
            # Count the file itself: the watcher may lag, and a row it has not
            # seen yet was still written before the workload returned.
            window["rows_at_end"] = len(complete_lines(path))
            # A distinct row seen after the workload proves the sampler was still
            # sampling at the end; a live but stalled sampler never delivers one.
            deadline = window["end_s"] + 3 * interval_ms / 1000 + 2
            while observed[-1][1] <= window["rows_at_end"]:
                if sampler.poll() is not None:
                    raise RuntimeError(f"power sampler exited early (status {sampler.returncode})")
                if clock() > deadline:
                    raise RuntimeError("power sampler stalled: no sample after the workload ended")
                sleep(poll_s)
        finally:
            stop.set()
            watcher.join(timeout=5)
            if sampler.poll() is None:
                sampler.terminate()
            sampler.wait(timeout=15)


def power_sample_errors(path, expected_power_w, window=None, interval_ms=POWER_SAMPLE_INTERVAL_MS):
    if not path.exists():
        return ["no in-run power samples"]
    try:
        samples = [parse_power_sample(line) for line in complete_lines(path)]
    except ValueError as error:
        return [str(error)]
    if not samples:
        return ["no in-run power samples"]
    errors = []
    highest = max(limit for _, limit in samples)
    if any(limit != expected_power_w for _, limit in samples):
        errors.append(f"in-run power limit left {expected_power_w:g} W (max {highest:g} W)")
    if window is not None:
        observed = window.get("observed", [])
        if "start_s" not in window or "end_s" not in window or not observed:
            errors.append("power sampling did not span the workload")
            return errors
        start, end = window["start_s"], window["end_s"]
        times = [t for t, _ in observed]
        counts = [n for _, n in observed]
        before = [t for t in times if t <= start]
        rows_at_end = window.get("rows_at_end")
        after = [t for t, n in observed if t > end and rows_at_end is not None and n > rows_at_end]
        if any(b <= a for a, b in zip(counts, counts[1:])):
            errors.append("power observations do not name distinct rows")
        elif not before or not after:
            errors.append("power samples do not bracket the workload")
        else:
            seen = [before[-1], *[t for t in times if start < t <= end], after[0]]
            gap = max(b - a for a, b in zip(seen, seen[1:])) * 1000
            if gap > 3 * interval_ms:
                errors.append(f"no power sample seen for {gap:.0f} ms during the workload "
                              f"(limit {3 * interval_ms} ms)")
        stamps = [stamp for stamp, _ in samples]
        if any(b < a for a, b in zip(stamps, stamps[1:])):
            errors.append("power sample timestamps went backwards (clock step); coverage unprovable")
        gaps = [(b - a).total_seconds() * 1000 for a, b in zip(stamps, stamps[1:])]
        if gaps and max(gaps) > 3 * interval_ms:
            errors.append(f"power samples have a {max(gaps):.0f} ms gap (limit {3 * interval_ms} ms)")
    return errors


def verify_preregistration(path, commit):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("pre-registration needs a full commit SHA")
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], check=True)
    registered = command_output("git", "show", f"{commit}:{path.as_posix()}")
    if not registered or path.read_text() != registered:
        raise ValueError("method file differs from the registered commit")


def summarize(raw_path, n, warmup):
    rows = [json.loads(line) for line in raw_path.read_text().splitlines()]
    if len(rows) != n + warmup:
        raise ValueError(f"expected {warmup} warm-up and {n} measured rows, got {len(rows)} total")
    collected = {}
    names = None
    for index, row in enumerate(rows):
        if row.get("warmup") is not (index < warmup):
            raise ValueError(f"incorrect warm-up flag on observation {index + 1}")
        metrics = row["metrics"]
        if index < warmup:
            continue
        if names is None:
            names = set(metrics)
        if not names or set(metrics) != names:
            raise ValueError("measured rows must have the same nonempty set of metrics")
        for name, values in metrics.items():
            if not isinstance(values, list):
                values = [values]
            if not values or any(type(value) not in {int, float} or not math.isfinite(value) for value in values):
                raise ValueError(f"metric {name} requires finite numeric samples")
            collected.setdefault(name, []).extend(values)

    distributions = {}
    for name, values in collected.items():
        values.sort()
        distributions[name] = {
            "sample_count": len(values),
            "p50": values[math.ceil(0.50 * len(values)) - 1],
            "p95": values[math.ceil(0.95 * len(values)) - 1],
        }
    return distributions


def write_summary(directory, metadata, errors):
    path = directory / "summary.json"
    with path.open("x") as file:
        data = {**metadata, "valid": not errors, "invalid_reasons": errors}
        json.dump(data, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
    return path


def run_workload(args):
    require_gpu_lock()
    # Check cleanliness before creating the raw files on a clean checkout.
    sha = command_output("git", "rev-parse", "HEAD").strip()
    dirty = bool(command_output("git", "status", "--porcelain"))
    timestamp = datetime.now(UTC).isoformat(timespec="microseconds")
    directory = Path("results", args.run_id)
    directory.mkdir(parents=True, exist_ok=False)
    raw_path = directory / "samples.jsonl"
    raw_path.touch(exist_ok=False)

    metadata = {
        "git_sha": sha,
        "git_dirty": dirty,
        "preregistration_sha": args.prereg_sha,
        "preregistration_file": str(args.prereg),
        "command_line": [sys.executable, *sys.argv],
        "workload_command_line": args.command,
        "timestamp_utc": timestamp,
        "python": platform.python_version(),
        "pytorch": None,
        "cuda": None,
        "model_id": args.model,
        "model_revision": args.revision,
        "dtype": args.dtype,
        "prompt_tokens": args.prompt_tokens,
        "output_tokens": args.output_tokens,
        "concurrency": args.concurrency,
        "warmup": args.warmup,
        "n": args.n,
        "expected_power_limit_w": args.power_w,
        "environment_start": None,
        "environment_end": None,
        "metrics": {},
        "raw_samples": raw_path.name,
        "power_samples": None,
    }
    errors = ["dirty Git checkout"] if dirty else []
    run_start_s = time.monotonic()
    try:
        metadata["environment_start"] = capture_environment()
        errors.extend(f"start: {error}" for error in environment_errors(
            metadata["environment_start"], args.power_w
        ))
        if dynamic_boost_active():
            errors.append("start: nvidia-powerd is active (Dynamic Boost can raise the power limit)")
        verify_preregistration(args.prereg, args.prereg_sha)
        import torch

        metadata["pytorch"] = str(torch.__version__)
        metadata["cuda"] = torch.version.cuda
        if not metadata["cuda"]:
            errors.append("PyTorch has no CUDA build")
        if not errors:
            power_path = directory / "power.csv"
            metadata["power_samples"] = power_path.name
            window = {}
            try:
                with power_sampler(power_path, window), (directory / "workload.log").open("x") as log:
                    subprocess.run(
                        args.command, check=True, stdout=log, stderr=subprocess.STDOUT,
                        env={**os.environ, "BELLOWS_SAMPLES": str(raw_path.resolve())},
                    )
            finally:
                errors.extend(f"run: {error}" for error in power_sample_errors(power_path, args.power_w, window))
                metadata["power_observations"] = window
            metadata["metrics"] = summarize(raw_path, args.n, args.warmup)
    except (Exception, KeyboardInterrupt) as error:
        errors.append(f"workload: {type(error).__name__}: {error}")
    finally:
        try:
            require_gpu_lock()
            metadata["environment_end"] = capture_environment()
            # Boost started mid-run may not have lifted the limit yet; check the daemon too.
            if dynamic_boost_active():
                errors.append("end: nvidia-powerd is active (Dynamic Boost can raise the power limit)")
            elif boost_activated_since(run_start_s):
                errors.append("end: nvidia-powerd was activated during the run")
            errors.extend(f"end: {error}" for error in environment_errors(
                metadata["environment_end"], args.power_w
            ))
        except (Exception, KeyboardInterrupt) as error:
            errors.append(f"end: {type(error).__name__}: {error}")
        details = directory / "details.json"
        if details.exists():
            try:
                metadata["workload_details"] = json.loads(details.read_text())
            except (OSError, ValueError) as error:
                errors.append(f"workload details: {error}")
        path = write_summary(directory, metadata, errors)
        print(f"{'invalid' if errors else 'valid'}: {path}")
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prereg", type=Path, required=True)
    parser.add_argument("--prereg-sha", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--dtype", required=True)
    parser.add_argument("--power-w", type=float, required=True)
    for name in ("prompt-tokens", "output-tokens", "concurrency", "warmup", "n"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command[:1] == ["--"]:
        args.command.pop(0)
    if not args.command or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.run_id):
        parser.error("expected a workload command and a safe run ID")
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("expected a full model revision SHA")
    if (
        min(args.prompt_tokens, args.output_tokens, args.warmup) < 0
        or args.n < 2 or args.concurrency < 1
        or not math.isfinite(args.power_w) or args.power_w <= 0
    ):
        parser.error("expected at least two measured observations and positive concurrency and power")
    return run_workload(args)


if __name__ == "__main__":
    raise SystemExit(main())
