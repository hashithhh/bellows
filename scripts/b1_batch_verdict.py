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
import subprocess
import sys
from pathlib import Path

from scripts import b1_run_support as support

SCORE = re.compile(r"^Mutation score: (\d+)/(\d+)$", re.M)
BASELINE = re.compile(r"^Baseline ([0-9a-f]{40})$", re.M)
# Where a run_mutants.sh run starts in a log: its Baseline line, or the line it prints when the
# baseline itself failed (that run then has no score and no kills of its own).
RUN_START = re.compile(r"^(Baseline [0-9a-f]{40}|INVALID baseline:.*)$", re.M)
# B1-batch §6 (b): the batch-path EOS and length mutants, killed through the batch engine.
EOS_MUTANTS = ("23-batch-eos-not-stopping", "24-batch-length-before-eos",
               "25-batch-eos-ignores-flag")
# Tests that reach the batch engine through /generate (§6 (b) asks for the server path): an
# engine-only kill such as test_b4_eos_and_length does not count.
SERVER_PATH_TESTS = ("test_batch_eos_on_the_last_allowed_token_through_the_server[",
                     "test_b1_strict_cpu[batch-")
# The measurement wrapper's record must describe the registered run (B1-batch §3).
REGISTERED = {"preregistration_file": "docs/prereg/B1-batch.md", "model_id": "Qwen/Qwen3-0.6B",
              "model_revision": "c1899de289a04d12100db370d81485cdf75e47ca",
              "expected_power_limit_w": 60.0}
# B10 (bench/prereg/B10.md §4): the same verdict for Crucible's gate runs.
REGISTERED_B10 = {"preregistration_file": "bench/prereg/B10.md", "model_id": "crucible-s25",
                  "model_revision": "39461b8a540c9ae901f4250bf1d444883bd9de44", "expected_power_limit_w": 60.0}
GPU_NAME = "NVIDIA GeForce RTX 4050 Laptop GPU"
TIER_DTYPE = {"strict": "fp32", "bf16": "bf16"}
ROOT = Path(__file__).resolve().parents[1]


def last_run(text):
    """The part of a log from its last Baseline line: a concatenated log cannot lend an earlier
    run's kills or score to the run that names the measured commit."""
    starts = [m.start() for m in RUN_START.finditer(text)]
    return text[starts[-1]:] if starts else text


def mutation_score(text):
    """(killed, total) from the last run's score line of a run_mutants.sh log, or None."""
    found = SCORE.findall(last_run(text))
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
    # One run per log, ending in its score: a concatenated or truncated log (a retry that died
    # before printing anything, say) cannot pass off an earlier run's evidence as this one's.
    if len(RUN_START.findall(text)) != 1 or len(SCORE.findall(text)) != 1 \
            or not SCORE.fullmatch(text.strip().splitlines()[-1] if text.strip() else ""):
        problems.append("the mutants log is not exactly one complete run ending in its score")
    text = last_run(text)
    # The score must agree with the run's own lines and with the committed mutant set, so a
    # truncated score line ("26/2") cannot pass.
    # Every committed mutant needs a completed outcome (KILLED or SURVIVED); an INVALID one (a
    # timeout, a skipped gate case) was not tested, so the score cannot stand for the set.
    score = mutation_score(text)
    outcomes = {}
    for verdict, name in re.findall(r"^(KILLED|SURVIVED) tests/mutants/([^:\s]+)\.patch",
                                    text, re.M):
        outcomes.setdefault(name, []).append(verdict)
    committed = sorted(p.stem for p in (ROOT / "tests" / "mutants").glob("[0-9]*-*.patch"))
    untested = [m for m in committed if len(outcomes.get(m, [])) != 1]
    kills = sum(v == ["KILLED"] for v in outcomes.values())
    if untested or set(outcomes) != set(committed) or score != (kills, len(committed)):
        problems.append(f"the mutants log has no single completed outcome for {untested[:5]}, or "
                        f"its score {score} disagrees with {kills} killed of {len(committed)}")
    baseline = BASELINE.findall(text)
    if not baseline:
        problems.append("the mutants log names no baseline commit")
    elif not measured_commit or not same_code(baseline[-1], measured_commit):
        problems.append(f"the mutants ran on {baseline[-1][:12]}, whose src/ and tests/ differ "
                        "from the measured commit's")
    for name in EOS_MUTANTS:
        lines = re.findall(rf"^KILLED tests/mutants/{re.escape(name)}\.patch: (.*)$", text, re.M)
        killers = [t.strip() for t in lines[-1].split(",")] if lines else []
        if not any(t.startswith(SERVER_PATH_TESTS) for t in killers):
            problems.append(f"batch EOS mutant {name} not killed through /generate in the log")
    return problems


def measurement_problems(summary, tier, registered=None):
    """Why the wrapper's summary.json is not a complete, valid record of the registered run."""
    problems = []
    if summary.get("valid") is not True or summary.get("invalid_reasons") != [] \
            or not summary.get("git_sha"):
        problems.append("no valid measurement record (summary.json invalid or incomplete)")
    problems += [f"measurement: {r}" for r in summary.get("invalid_reasons") or []]
    if summary.get("git_dirty") is not False:
        problems.append("the measured tree was dirty or not recorded")
    want = {**(registered or REGISTERED), "dtype": TIER_DTYPE.get(tier)}
    for key, need in want.items():
        got = summary.get(key)
        same = (str(got).endswith(need) if key == "preregistration_file"
                else got == need if not isinstance(need, float)
                else isinstance(got, (int, float)) and float(got) == need)
        if not same:
            problems.append(f"measurement {key} is {got!r}, registered {need!r}")
    problems += gpu_problems(summary)
    return problems


def gpu_problems(summary):
    """The registered GPU, at both ends of the attempt."""
    names = [(summary.get(f"environment_{end}") or {}).get("gpu_name") for end in ("start", "end")]
    return [] if names == [GPU_NAME, GPU_NAME] else [
        f"measurement GPU is {names!r}, registered {GPU_NAME!r}"]


# B1-batch amendment for ADR-018: present in the rules an attempt recorded at its start.
# A draft carries "(DRAFT" in its heading instead of a date, so it never matches.
ADR018_HEADING = re.compile(r"^## Amendment \d{4}-\d{2}-\d{2} — ADR-018\b", re.M)
EOS_ONLY = re.compile(r"^fail: gate-\d+: EOS check failed\b")


def adr018_in_force(rules_sha, root=ROOT):
    """Whether docs/prereg/B1-batch.md at the attempt's recorded rules commit carries the ADR-018
    amendment. A later amendment never re-scores an earlier attempt (B1-batch §6).
    Returns None when the recorded commit cannot be read (a shallow clone, say): the rules in
    force are then unknown, and the caller must not fall back to either set."""
    if not rules_sha:
        return False
    try:
        text = subprocess.run(["git", "-C", str(root), "show",
                               f"{rules_sha}:docs/prereg/B1-batch.md"],
                              check=True, capture_output=True, text=True).stdout
    except subprocess.CalledProcessError:
        return None
    return bool(ADR018_HEADING.search(text))


# B1.md §2: the software pinned at registration (uv.lock, cu132 extra for the GPU).
PINNED_PACKAGES = {"torch": "2.15.0+cu132", "transformers": "5.26.0", "tokenizers": "0.23.3"}


def eos_judge_problems(judge, captures_sha256, epsilon, measured_commit=None, torch=None):
    """Why a scripts/b1_warm_judge.py result cannot stand as this attempt's judgment of its
    ignore_eos=false streams (ADR-018 clause 2). Returns (invalid, failing)."""
    if judge is None:
        return ["no judge of the ignore_eos=false streams (scripts/b1_warm_judge.py)"], []
    summary = judge.get("summary") or {}
    invalid = []
    if not captures_sha256 or judge.get("captures_sha256") != captures_sha256:
        invalid.append("the stream judge did not score this attempt's captures.json")
    if epsilon is None or summary.get("epsilon") != epsilon:
        invalid.append(f"the stream judge used ε {summary.get('epsilon')!r}, the attempt "
                       f"{epsilon!r}")
    # R and the gate prompts come from the judge's checkout: it must be the measured code.
    if not measured_commit or judge.get("git_sha") != measured_commit \
            or judge.get("git_dirty") is not False:
        invalid.append(f"the stream judge ran on {judge.get('git_sha')!r} (dirty "
                       f"{judge.get('git_dirty')!r}), not the measured commit {measured_commit!r}")
    if judge.get("packages") != PINNED_PACKAGES or torch != PINNED_PACKAGES["torch"]:
        invalid.append(f"the stream judge ran on {judge.get('packages')!r} and the attempt on "
                       f"torch {torch!r}; registered {PINNED_PACKAGES!r}")
    if judge.get("code_changed"):
        invalid.append("the judge's checkout changed while it ran")
    if judge.get("input_problems") != []:
        invalid.append(f"the stream judge's model or gate inputs: {judge.get('input_problems')!r}")
    if "o_nonfinite" not in summary or summary["o_nonfinite"]:
        invalid.append(f"oracle O gave non-finite logits: {summary.get('o_nonfinite')!r}")
    failing = []
    if summary.get("verdict") != "pass" or summary.get("failing"):
        rows = {r.get("prompt"): r for r in judge.get("prompts") or []}
        for name in summary.get("failing") or ["(unnamed)"]:
            row = rows.get(name, {})
            why = ([row["problem"]] if row.get("problem") else []) \
                + (["did not stop at its own first EOS (or run to length)"]
                   if row.get("eos_ok") is False else []) \
                + [f"fails {c}" for c in row.get("failing") or []]
            failing.append(f"ignore_eos=false stream {name}: {'; '.join(why) or 'fails'}")
    return invalid, failing


def party_package_problems(run_dir, parties=("E", "R", "O")):
    """The parties (E, R and O of the attempt; R and O of the judge) ran on B1.md §2's pinned
    software: each party records what its own interpreter imported."""
    problems = []
    for party in parties:
        got = read_or_empty(Path(run_dir) / "parties" / party / "packages.json")
        if got != PINNED_PACKAGES:
            problems.append(f"party {party} ran on {got or None!r}, registered {PINNED_PACKAGES!r}")
    return problems


def apply_adr018(result, b1, judge, captures_sha256, measured_commit=None, torch=None,
                 parties=()):
    """ADR-018 (bf16, batch > 1), applied over §5: B1.md §8's identity clause gives way to the
    judge of every ignore_eos=false stream by R and O. Order: INVALID (the measurement or the
    attempt, then the judge itself); FAIL (any other failure, or the judge fails a stream);
    INVALID (a coverage miss); else PASS."""
    if b1.get("tier") != "bf16":
        return result
    reasons = (b1.get("batch_verdict") or {}).get("reasons") or []
    invalid, failing = eos_judge_problems(judge, captures_sha256,
                                          (b1.get("summary") or {}).get("epsilon"),
                                          measured_commit, torch)
    invalid = list(parties) + invalid
    other = [r for r in reasons if r.startswith("fail: ") and not EOS_ONLY.match(r)]
    missed = [r for r in reasons if r.startswith("coverage missed")]
    replaced = [r for r in reasons if EOS_ONLY.match(r)]
    result["reasons"] = ([r for r in result["reasons"] if r not in replaced]
                         + [f"ADR-018: {r}" for r in invalid + failing])
    if result.get("invalid") or any(r.startswith("invalid: ") for r in reasons):
        return result  # an invalid measurement or attempt stays INVALID, with every reason
    result["verdict"] = ("INVALID" if invalid else "FAIL" if other or failing
                         else "INVALID" if missed else "PASS")
    result["adr018"] = {"identity_failures_replaced": len(replaced),
                        "judge": (judge or {}).get("summary")}
    return result


def combine(b1, summary, score, *, log_sha=None, mutants=(), inputs=None, registered=None):
    """§5's table over the whole record. `mutants`: mutant_problems() of the log. Returns
    {"verdict", "reasons", ...}."""
    provisional = b1.get("batch_verdict") or {}
    invalid = measurement_problems(summary, b1.get("tier"), registered)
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
            "invalid": invalid,
            "coverage_run": (b1.get("coverage") or {}).get("run"),
            "rules_sha": batch.get("rules_sha"), "git_sha": summary.get("git_sha"),
            "git_dirty": summary.get("git_dirty"),
            "mutation_score": None if score is None else f"{score[0]}/{score[1]}",
            "mutants_log_sha256": log_sha,
            # B5 §1 binds this verdict to the exact files it judged.
            "inputs_sha256": inputs or {}}


def read_or_empty(path):
    try:
        return support.read_json(path)
    except (OSError, ValueError):
        return {}


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--mutants-log", type=Path, required=True)
    parser.add_argument("--eos-judge", type=Path,
                        help="bf16 under ADR-018: warm.json from scripts/b1_warm_judge.py on this "
                             "run directory")
    parser.add_argument("--registration", choices=("b1-batch", "b10"), default="b1-batch",
                        help="b10: a Crucible gate run (bench/prereg/B10.md §4)")
    args = parser.parse_args(argv)
    # The wrapper's record first: when a start check fails the workload never runs, so b1.json
    # may be absent, and the attempt still gets its INVALID verdict with the recorded reasons.
    summary = read_or_empty(args.run_dir / "summary.json")
    b1 = read_or_empty(args.run_dir / "b1.json")
    try:
        text = args.mutants_log.read_text(encoding="utf-8")
    except (OSError, ValueError) as error:
        text = f"(unreadable: {error})"  # still INVALID: no score, no baseline, no kills
    inputs = {name: file_sha256(args.run_dir / name) for name in ("b1.json", "summary.json")
              if (args.run_dir / name).exists()}
    copy = args.run_dir / "mutants.log"
    try:
        if args.mutants_log.resolve() != copy.resolve():
            copy.write_text(text, encoding="utf-8")
    except OSError as error:
        text += f"\n(could not keep a copy of the log: {error})"  # makes the evidence fail
    result = combine(b1, summary, mutation_score(text),
                     log_sha=hashlib.sha256(text.encode()).hexdigest(),
                     mutants=mutant_problems(text, summary.get("git_sha")), inputs=inputs,
                     registered=REGISTERED_B10 if args.registration == "b10" else None)
    in_force = adr018_in_force((b1.get("batch") or {}).get("rules_sha"))
    if in_force is None:
        result["verdict"] = "INVALID"
        result["reasons"].append("the attempt's recorded B1 rules commit cannot be read here, so "
                                 "the rules in force are unknown (finalize in a full clone)")
    elif in_force:
        judge = (read_or_empty(args.eos_judge) or None) if args.eos_judge else None
        captures = args.run_dir / "captures.json"
        result = apply_adr018(result, b1, judge,
                              file_sha256(captures) if captures.exists() else None,
                              summary.get("git_sha"), summary.get("pytorch"),
                              party_package_problems(args.run_dir)
                              + ([f"judge {p}" for p in party_package_problems(
                                  args.eos_judge.parent, ("R", "O"))] if args.eos_judge else []))
    support.write_json(args.run_dir / "verdict.json", result)
    print(result["verdict"], *result["reasons"][:10], sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
