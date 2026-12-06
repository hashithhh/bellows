"""The verdict of one B1-at-batch>1 attempt (docs/prereg/B1-batch.md §5), written after the run.

`scripts/b1_gpu.py run --batch ...` writes a provisional verdict into b1.json while it runs, but
two parts of §5 exist only afterwards: the measurement wrapper's validity record (summary.json,
written when the workload has exited) and the mutation score B1.md §9 requires. This combines
them, validity first, and writes verdict.json beside b1.json:

    python -m scripts.b1_batch_verdict results/<run-id> --mutants-log <run_mutants.sh output>

The log is copied into the run directory as evidence.
"""

import argparse
import hashlib
import re
import shutil
import sys
from pathlib import Path

from scripts import b1_run_support as support

SCORE = re.compile(r"^Mutation score: (\d+)/(\d+)$", re.M)


def mutation_score(text):
    """(killed, total) from the last score line of a run_mutants.sh log, or None."""
    found = SCORE.findall(text)
    return tuple(map(int, found[-1])) if found else None


def combine(b1, summary, score, *, log_sha=None):
    """§5's table over the whole record. Returns {"verdict", "reasons", ...}."""
    provisional = b1.get("batch_verdict") or {}
    invalid = [f"measurement: {r}" for r in summary.get("invalid_reasons", [])]
    if not provisional:
        invalid.append("b1.json has no batch verdict (not a batch run)")
    batch = b1.get("batch") or {}
    if batch.get("rules_sha") != batch.get("rules_sha_at_end"):
        invalid.append("the B1 rules changed during the attempt")
    if score is None:
        invalid.append("no mutation score (B1.md §9 field missing)")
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
                     log_sha=hashlib.sha256(text.encode()).hexdigest())
    support.write_json(args.run_dir / "verdict.json", result)
    print(result["verdict"], *result["reasons"][:10], sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
