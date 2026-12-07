"""B1 process boundaries and calibration artifact handoff. This module loads no model.

A party (B1.md §3) runs in a fresh process started by `launch_party`. Inside it, `run_party`
records the D7 environment before Torch is imported, sets the arithmetic policy in item 1's
order, writes the start read-back, calls the entry point, and writes the end read-back. The
parent then calls `finish_party`, which trusts nothing the child said: it requires exit 0 and
both files, checks them again, and writes `exit.json`. `write_calibration_result` reads only
evidence directories that `finish_party` accepted, so the calibration record is bound to what
the parties wrote, not to dictionaries a caller assembled.
"""

import argparse
from importlib import import_module
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading


HARNESS_DIR = Path(__file__).resolve().parents[1] / "tests" / "b1"
BATCH_SIZES = (1, 4, 16)
SYSTEM_ENVIRONMENT = {"PATH": os.defpath, "LC_ALL": "C.UTF-8"}
DTYPES = ("fp32", "bf16")


def load_harness():
    """The B1 harness (tests/b1/harness.py) from any process: a party has it on PYTHONPATH, a
    parent such as a calibration driver may not. Refuses a different module named `harness`."""
    if str(HARNESS_DIR) not in sys.path:
        sys.path.append(str(HARNESS_DIR))
    import harness

    if Path(harness.__file__).resolve() != HARNESS_DIR / "harness.py":
        raise ImportError(f"`harness` resolved to {harness.__file__}, not {HARNESS_DIR}")
    return harness


def party_environment(repo, cuda_visible_devices):
    """Start with an explicit environment, including the registered device selection."""
    repo = Path(repo).resolve()
    return {
        **SYSTEM_ENVIRONMENT,
        "CUDA_VISIBLE_DEVICES": cuda_visible_devices,
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": os.pathsep.join(str(path) for path in (repo, repo / "src", repo / "tests/b1")),
    }


def launch_party(repo, entry_point, arguments, *, evidence, backend, dtype, cuda_visible_devices):
    """Launch a fresh party. The caller owns the measurement lock and must call `finish_party`."""
    command = [
        sys.executable, "-m", "scripts.b1_run_support", str(Path(evidence).resolve()),
        backend, dtype, entry_point, *arguments,
    ]
    return subprocess.Popen(command, cwd=repo, env=party_environment(repo, cuda_visible_devices))


def encode_json(record):
    """Strict JSON text, or ValueError. Encoding happens before any file is opened, so a value
    that cannot be encoded (NaN, Infinity) never leaves a truncated file behind."""
    return json.dumps(record, allow_nan=False, indent=2, sort_keys=True) + "\n"


def write_json(path, record):
    text = encode_json(record)
    with Path(path).open("x", encoding="utf-8") as output:
        output.write(text)


def read_json(path):
    def reject(name):
        raise ValueError(f"{name} is not JSON")

    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)


def check_launch(environment, backend, dtype, harness):
    forbidden = sorted(environment.keys() - harness.ENV_ALLOWED)
    if forbidden:
        raise ValueError(f"D7 forbids launch variables: {forbidden}")
    if dtype not in DTYPES or backend not in harness.SDP_BACKENDS or (
        dtype == "fp32" and backend != harness.FP32_BACKEND
    ):
        raise ValueError(f"invalid D7 backend {backend!r} for {dtype}")


def single_problems(readback, label, backend, dtype, harness):
    problems = [f"{label}: {p}" for p in harness.policy_problems(readback, dtype == "fp32")]
    sdp = readback.get("sdp_enabled") if type(readback) is dict else None
    if type(sdp) is not dict or sdp.get(backend) is not True:
        problems.append(f"{label}: backend {backend!r} is not the enabled one")
    return problems


def readback_problems(start, end, backend, dtype, harness):
    """Everything wrong with one party's pair of read-backs; [] if both hold the policy."""
    problems = single_problems(start, "start", backend, dtype, harness)
    problems += single_problems(end, "end", backend, dtype, harness)
    if type(start) is dict and type(end) is dict:
        if harness.policy_key(start) != harness.policy_key(end):
            problems.append("arithmetic policy changed between the start and end read-backs")
        if start.get("environment") != end.get("environment"):
            problems.append("environment record changed between the start and end read-backs")
    return problems


def run_party(evidence, backend, dtype, entry_point, arguments):
    """Call an entry point that must return only after its forwards and workers have stopped."""
    harness = load_harness()

    if "torch" in sys.modules:
        raise RuntimeError("B1 launch must capture its environment before importing Torch")
    environment = harness.arithmetic_environment()
    check_launch(environment, backend, dtype, harness)

    import torch

    # B1.md §5 D7 item 1: this order, every launch.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    torch.backends.cuda.matmul.fp32_precision = "none"
    for name in harness.SDP_BACKENDS:
        getattr(torch._C, f"_set_sdp_use_{name}")(name == backend)

    evidence = Path(evidence)
    evidence.mkdir(parents=True)  # never exist_ok: a party's evidence is written once
    start = harness.precision_settings(environment)
    write_json(evidence / "start.json", start)
    # B1.md §2 pins the software; recorded per party, since a party's interpreter is its own.
    from importlib import metadata

    write_json(evidence / "packages.json", {name: metadata.version(name)
                                            for name in ("torch", "transformers", "tokenizers")})
    problems = single_problems(start, "start", backend, dtype, harness)
    if problems:
        raise ValueError(f"D7 start read-back failed for {backend}: {problems}")

    module, function = entry_point.split(":", 1)
    try:
        getattr(import_module(module), function)(arguments)
    except SystemExit as stop:
        # An entry point that exits on its own has not "returned after its last forward".
        raise RuntimeError(f"entry point {entry_point} exited ({stop.code!r}) instead of returning")

    # A thread still alive could change the policy after the end read-back, so the read-back
    # would not describe the forwards it ran.
    alive = [t.name for t in threading.enumerate() if t is not threading.main_thread()]
    if alive:
        raise RuntimeError(f"entry point {entry_point} returned with threads still alive: {alive}")

    end = harness.precision_settings(environment)
    write_json(evidence / "end.json", end)
    problems = readback_problems(start, end, backend, dtype, harness)
    if problems:
        raise ValueError(f"D7 end read-back failed or changed during execution: {problems}")


def finish_party(process, evidence, *, backend, dtype, timeout=None):
    """Wait for a party and accept it only on exit 0 with both read-backs passing again here.

    Writes `exit.json` in the evidence directory: the return code and the problems found, so a
    rejected party stays on record. Returns {"start", "end"} or raises ValueError.
    """
    harness = load_harness()

    returncode = process.wait(timeout=timeout)
    evidence = Path(evidence)
    problems = [] if returncode == 0 else [f"party exited {returncode}"]
    readbacks = {}
    for label in ("start", "end"):
        try:
            readbacks[label] = read_json(evidence / f"{label}.json")
        except (OSError, ValueError) as error:
            problems.append(f"{label}.json unreadable: {error}")
    if len(readbacks) == 2:
        problems += readback_problems(readbacks["start"], readbacks["end"], backend, dtype, harness)
    evidence.mkdir(parents=True, exist_ok=True)  # a party refused before mkdir keeps a record
    write_json(evidence / "exit.json", {
        "returncode": returncode, "backend": backend, "dtype": dtype, "problems": problems,
    })
    if problems:
        raise ValueError(f"party in {evidence} rejected: {problems}")
    return readbacks


def accepted_readbacks(evidence):
    """Read-backs of a party that `finish_party` accepted, with []; (None, problems) otherwise."""
    evidence = Path(evidence)
    try:
        record = read_json(evidence / "exit.json")
        start, end = read_json(evidence / "start.json"), read_json(evidence / "end.json")
    except (OSError, ValueError) as error:
        return None, [f"{evidence}: not a finished party: {error}"]
    if type(record) is not dict or record.get("returncode") != 0 or record.get("problems") != []:
        return None, [f"{evidence}: finish_party did not accept this party: {record!r}"]
    return {"start": start, "end": end, "backend": record.get("backend"),
            "dtype": record.get("dtype")}, []


def write_calibration_result(
    path, *, runner_summary, delta_by_batch, evidence, strict_divergences, invalid=(),
):
    """Combine a finished runner record with calibration evidence. Keep invalid attempts.

    `evidence` maps each calibration process name to the evidence directory of a party that
    `finish_party` accepted. The bf16 process is named `harness.BF16_PROCESS`.
    """
    harness = load_harness()

    errors = list(invalid)
    try:
        encode_json(runner_summary)
    except (TypeError, ValueError) as error:
        errors.append(f"measurement runner summary is not strict JSON: {error}")
        runner_summary = {"runner_summary_repr": repr(runner_summary)}
    if type(runner_summary) is not dict:
        errors.append("measurement runner summary is not an object")
        runner_summary = {"runner_summary_repr": repr(runner_summary)}
    runner_errors = runner_summary.get("invalid_reasons")
    if runner_summary.get("valid") is not True or runner_errors != []:
        if type(runner_errors) is list and runner_errors:
            errors.extend(f"measurement runner: {reason}" for reason in runner_errors)
        else:
            errors.append("measurement runner did not validate the workload")
    if type(strict_divergences) is not int or strict_divergences != 0:
        errors.append("the strict premise check did not finish with zero divergences")

    settings, start_settings = {}, {}
    if harness.BF16_PROCESS not in evidence or len(evidence) < 2:
        errors.append(f"calibration needs a {harness.BF16_PROCESS!r} party and an fp32 party")
    for name, directory in sorted(evidence.items()):
        party, problems = accepted_readbacks(directory)
        errors.extend(f"{name}: {p}" for p in problems)
        if party is None:
            continue
        want = "bf16" if name == harness.BF16_PROCESS else "fp32"
        if party["dtype"] != want:
            errors.append(f"{name}: party ran as {party['dtype']!r}, calibration needs {want}")
        errors.extend(f"{name}: {p}" for p in readback_problems(
            party["start"], party["end"], party["backend"], want, harness,
        ))
        start_settings[name], settings[name] = party["start"], party["end"]

    delta = None
    epsilon = None
    batch_count = harness.CALIBRATION_N // len(BATCH_SIZES)
    if set(delta_by_batch) != set(BATCH_SIZES) or any(
        len(values) != batch_count
        or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in values)
        for values in delta_by_batch.values()
    ):
        errors.append("missing or invalid calibration delta observations")
    else:
        values = sorted(x for batch in BATCH_SIZES for x in delta_by_batch[batch])
        delta = {f"p{p}": values[math.ceil(p * len(values) / 100) - 1] for p in (50, 95, 99)}
        delta.update(
            n=len(values), max=values[-1],
            max_by_batch={str(b): max(delta_by_batch[b]) for b in BATCH_SIZES},
        )
        rounded = harness.epsilon_from_max(delta["max"])
        if not math.isfinite(rounded) or (delta["max"] > 0 and rounded <= delta["max"]):
            errors.append("calibration epsilon did not round strictly above the positive maximum")
        if not errors:
            epsilon = rounded

    record = {
        **runner_summary, "valid": not errors, "invalid": errors, "invalid_reasons": errors,
        "delta": delta, "epsilon": epsilon, "settings": settings, "start_settings": start_settings,
        "fp32_divergences": strict_divergences,
    }
    write_json(path, record)
    return record


def load_registered_calibration(repo, path, commit, epsilon):
    """The calibration envelope for a bf16 gate run, checked against the signed ε.

    `harness.load_calibration` does the provenance work (full sha, ancestor of HEAD, working copy
    equal to the committed blob, Git run with its own environment); this adds the ε checks.
    """
    harness = load_harness()

    loaded = harness.load_calibration(path, repo=repo, commit=commit)
    problems = harness.calibration_problems(loaded, epsilon)
    if problems:
        raise ValueError(f"calibration does not validate against the signed epsilon: {problems}")
    maximum = loaded["record"]["delta"]["max"]
    if maximum > 0 and epsilon <= maximum:
        raise ValueError("signed epsilon is not strictly above the positive calibrated maximum")
    return loaded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("backend")
    parser.add_argument("dtype", choices=DTYPES)
    parser.add_argument("entry_point", help="module:function that takes a list of arguments")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    run_party(args.evidence, args.backend, args.dtype, args.entry_point, args.arguments)


if __name__ == "__main__":
    main()
