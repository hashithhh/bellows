"""B1 process boundaries and calibration artifact handoff. This module loads no model."""

import argparse
from importlib import import_module
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys


BATCH_SIZES = (1, 4, 16)
SYSTEM_ENVIRONMENT = {"PATH": os.defpath, "LC_ALL": "C.UTF-8"}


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
    """Launch a fresh party. The caller owns its lifecycle and the measurement lock."""
    command = [
        sys.executable, "-m", "scripts.b1_run_support", str(Path(evidence).resolve()),
        backend, dtype, entry_point, *arguments,
    ]
    return subprocess.Popen(command, cwd=repo, env=party_environment(repo, cuda_visible_devices))


def write_json(path, record):
    with Path(path).open("x", encoding="utf-8") as output:
        json.dump(record, output, allow_nan=False, indent=2, sort_keys=True)
        output.write("\n")


def run_party(evidence, backend, dtype, entry_point, arguments):
    """Call an entry point that returns only after its forwards and workers have stopped."""
    import harness

    if "torch" in sys.modules:
        raise RuntimeError("B1 launch must capture its environment before importing Torch")
    environment = harness.arithmetic_environment()
    forbidden = sorted(environment.keys() - harness.ENV_ALLOWED)
    if forbidden:
        raise ValueError(f"D7 forbids launch variables: {forbidden}")
    fp32 = dtype == "fp32"
    if dtype not in ("fp32", "bf16") or backend not in harness.SDP_BACKENDS or (
        fp32 and backend != harness.FP32_BACKEND
    ):
        raise ValueError(f"invalid D7 backend {backend!r} for {dtype}")

    import torch

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    torch.backends.cuda.matmul.fp32_precision = "none"
    for name in harness.SDP_BACKENDS:
        getattr(torch._C, f"_set_sdp_use_{name}")(name == backend)

    evidence.mkdir()
    start = harness.precision_settings(environment)
    write_json(evidence / "start.json", start)
    problems = harness.policy_problems(start, fp32)
    if problems or start["sdp_enabled"].get(backend) is not True:
        raise ValueError(f"D7 start read-back failed for {backend}: {problems}")

    module, function = entry_point.split(":", 1)
    getattr(import_module(module), function)(arguments)

    end = harness.precision_settings(environment)
    write_json(evidence / "end.json", end)
    problems = harness.policy_problems(end, fp32)
    if problems or harness.policy_key(start) != harness.policy_key(end):
        raise ValueError(f"D7 end read-back failed or changed during execution: {problems}")


def write_calibration_result(
    path, *, runner_summary, delta_by_batch, settings, start_settings, strict_divergences, invalid=(),
):
    """Combine a finished runner record with calibration evidence. Keep invalid attempts."""
    import harness

    errors = list(invalid)
    runner_errors = runner_summary.get("invalid_reasons")
    if runner_summary.get("valid") is not True or runner_errors != []:
        if type(runner_errors) is list and runner_errors:
            errors.extend(f"measurement runner: {reason}" for reason in runner_errors)
        else:
            errors.append("measurement runner did not validate the workload")
    if type(strict_divergences) is not int or strict_divergences != 0:
        errors.append("the strict premise check did not finish with zero divergences")

    if "bf16" not in settings or len(settings) < 2 or settings.keys() != start_settings.keys():
        errors.append("missing start or end read-back for calibration parties")
    for label, party in (("start", start_settings), ("end", settings)):
        for name, readback in party.items():
            errors.extend(f"{name} {label}: {problem}" for problem in harness.policy_problems(
                readback, fp32=name != "bf16",
            ))
    for name in settings.keys() & start_settings.keys():
        start, end = start_settings[name], settings[name]
        if isinstance(start, dict) and isinstance(end, dict) and (
            harness.policy_key(start) != harness.policy_key(end)
            or start.get("environment") != end.get("environment")
        ):
            errors.append(f"arithmetic policy changed between read-backs for {name}")

    delta = None
    epsilon = None
    batch_count = harness.CALIBRATION_N // len(BATCH_SIZES)
    if set(delta_by_batch) != set(BATCH_SIZES) or any(
        len(values) != batch_count or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in values)
        for values in delta_by_batch.values()
    ):
        errors.append("missing or invalid calibration delta observations")
    else:
        values = sorted(x for batch in BATCH_SIZES for x in delta_by_batch[batch])
        delta = {f"p{p}": values[math.ceil(p * len(values) / 100) - 1] for p in (50, 95, 99)}
        delta.update(
            n=len(values), max=values[-1], max_by_batch={str(b): max(delta_by_batch[b]) for b in BATCH_SIZES},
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
    """Bind the harness calibration envelope to the artifact named by the signed method."""
    import harness

    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("calibration requires a full Git commit SHA")
    repo = Path(repo).resolve()
    path = (repo / path).resolve()
    relative = path.relative_to(repo).as_posix()
    git_environment = SYSTEM_ENVIRONMENT | {"GIT_NO_REPLACE_OBJECTS": "1"}
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=repo, env=git_environment, check=True,
    )
    data = subprocess.check_output(["git", "show", f"{commit}:{relative}"], cwd=repo, env=git_environment)
    loaded = harness.load_calibration(path)
    if loaded["sha256"] != hashlib.sha256(data).hexdigest():
        raise ValueError("calibration result differs from its registered Git blob")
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
    parser.add_argument("dtype", choices=("fp32", "bf16"))
    parser.add_argument("entry_point", help="module:function that takes a list of arguments")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    run_party(args.evidence, args.backend, args.dtype, args.entry_point, args.arguments)


if __name__ == "__main__":
    main()
