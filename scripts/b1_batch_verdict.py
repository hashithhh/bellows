"""The verdict of one B1-at-batch>1 attempt (docs/prereg/B1-batch.md §5), written after the run.

`scripts/b1_gpu.py run --batch ...` writes a provisional verdict into b1.json while it runs, but
two parts of §5 exist only afterwards: the measurement wrapper's validity record (summary.json,
written when the workload has exited) and the mutation score B1.md §9 requires. This combines
them, validity first, and writes verdict.json beside b1.json:

    python -m scripts.b1_batch_verdict results/<run-id> --mutants-log <run_mutants.sh output>

The log is copied into the run directory as evidence. It counts only if it is a full run of the
committed mutants on a commit whose `src/` and `tests/` trees equal the measured commit's, and it
kills the batch-path EOS mutants (B1-batch §6 (b), the CPU EOS fallback).
"""

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

from scripts import b1_run_support as support

SCORE = re.compile(r"^Mutation score: (\d+)/(\d+)$", re.M)
BASELINE = re.compile(r"^Baseline ([0-9a-f]{40})$", re.M)
# B1-batch §6 (b): the batch-path EOS and length mutants, killed through the batch engine.
EOS_MUTANTS = ("23-batch-eos-not-stopping", "24-batch-length-before-eos",
               "25-batch-eos-ignores-flag")
ROOT = Path(__file__).resolve().parents[1]


def mutation_score(text):
    """(killed, total) from the last score line of a run_mutants.sh log, or None."""
    found = SCORE.findall(text)
    return tuple(map(int, found[-1])) if found else None


def trees(commit, root=ROOT):
    """The src/ and tests/ tree ids of a commit, or None if git does not know it."""
    try:
        return tuple(subprocess.run(["git", "-C", str(root), "rev-parse", f"{commit}:{d}"],
                                    check=True, capture_output=True, text=True).stdout.strip()
                     for d in ("src", "tests"))
    except subprocess.CalledProcessError:
        return None


def mutant_problems(text, measured_commit, same_code=None):
    """Why a run_mutants.sh log cannot stand as this attempt's mutation evidence."""
    same_code = same_code or (lambda a, b: trees(a) is not None and trees(a) == trees(b))
    problems = []
    baseline = BASELINE.findall(text)
    if not baseline:
        problems.append("the mutants log names no baseline commit")
    elif not measured_commit or not same_code(baseline[-1], measured_commit):
        problems.append(f"the mutants ran on {baseline[-1][:12]}, whose src/ and tests/ differ "
                        "from the measured commit's")
    for name in EOS_MUTANTS:
        if not re.search(rf"^KILLED tests/mutants/{re.escape(name)}\.patch:", text, re.M):
            problems.append(f"batch EOS mutant {name} not killed in the log")
    return problems


def combine(b1, summary, score, *, log_sha=None, mutants=()):
    """§5's table over the whole record. `mutants`: mutant_problems() of the log. Returns
    {"verdict", "reasons", ...}."""
    provisional = b1.get("batch_verdict") or {}
    invalid = []
    if summary.get("invalid_reasons") != [] or not summary.get("git_sha"):
        invalid.append("no valid measurement record (summary.json invalid or incomplete)")
    invalid += [f"measurement: {r}" for r in summary.get("invalid_reasons") or []]
    if summary.get("git_dirty") is not False:
        invalid.append("the measured tree was dirty or not recorded")
    if not provisional or not provisional.get("provisional"):
        invalid.append("b1.json has no provisional batch verdict (not a batch run)")
    batch = b1.get("batch") or {}
    if not batch.get("rules_sha") or batch.get("rules_sha") != batch.get("rules_sha_at_end"):
        invalid.append("the B1 rules sha is missing or changed during the attempt")
    if score is None:
        invalid.append("no mutation score (B1.md §9 field missing)")
    invalid += [f"mutation evidence: {p}" for p in mutants]
    reasons = invalid + list(provisional.get("reasons", []))
    if score is not None and score[0] != score[1]:
        reasons.append(f"mutants survived: {score[0]}/{score[1]} killed")
    verdict = "INVALID" if invalid else provisional.get("verdict", "INVALID")
    return {"verdict": verdict, "reasons": reasons, "provisional": provisional.get("verdict"),
            "coverage_run": (b1.get("coverage") or {}).get("run"),
            "rules_sha": batch.get("rules_sha"), "git_sha": summary.get("git_sha"),
            "git_dirty": summary.get("git_dirty"),
            "mutation_score": None if score is None else f"{score[0]}/{score[1]}",
            "mutants_log_sha256": log_sha}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--mutants-log", type=Path, required=True)
    args = parser.parse_args(argv)
    b1 = support.read_json(args.run_dir / "b1.json")
    summary = support.read_json(args.run_dir / "summary.json")
    text = args.mutants_log.read_text(encoding="utf-8")
    shutil.copyfile(args.mutants_log, args.run_dir / "mutants.log")
    result = combine(b1, summary, mutation_score(text),
                     log_sha=hashlib.sha256(text.encode()).hexdigest(),
                     mutants=mutant_problems(text, summary.get("git_sha")))
    support.write_json(args.run_dir / "verdict.json", result)
    print(result["verdict"], *result["reasons"][:10], sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
