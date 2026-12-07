"""scripts/b1_batch_coverage.py on real batch-engine traces (CPU, lively tiny model) and on
tampered copies: B1-batch §4 requirements and the §5 verdict table."""

import copy

import pytest
from support import require_module

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")
qwen3 = require_module("bellows.model.qwen3")
batch_mod = require_module("bellows.batch_engine")
engine_mod = require_module("bellows.engine")
from bellows.kv.allocator import KVPool  # noqa: E402
from scripts import b1_batch_coverage as cov  # noqa: E402


def run_trace(model, cases, blocks, max_batch):
    pool = KVPool(model.config, blocks, block_size=4, dtype=torch.float32, device="cpu")
    eng = batch_mod.BatchEngine(model, max_len=128, eos_ids=(), kv_pool=pool,
                                max_batch=max_batch, trace=True)
    eng.start()
    try:
        reqs = [eng.submit(p, 32, ignore_eos=True) for p, _ in cases for _ in range(2)]
        sent = []
        for r in reqs:
            tokens = []
            while not isinstance(event := r.events.get(timeout=60), engine_mod.Done):
                tokens.append(event.token_id)
            sent.append({"prompt_ids": list(r.prompt_ids), "t_submit": event.t_submit,
                         "tokens": tokens})
    finally:
        eng.stop()
    return eng.trace, sent


@pytest.fixture(scope="module")
def lively(lively_checkpoint):
    return qwen3.load(lively_checkpoint, dtype=torch.float32)


@pytest.fixture(scope="module")
def pressure(lively, lively_cases):
    return run_trace(lively, lively_cases, 20, 16)


def test_pressure_trace_meets_g2_except_full_batch(pressure):
    trace, sent = pressure
    c = cov.check(trace, sent, "G2")
    r = c["requirements"]
    assert r["at_least_one_preemption"] and r["every_preemption_resumed_exactly"]
    assert r["every_victim_finished"] and r["every_request_finished"]
    assert r["streams_match_trace_in_send_order"]
    # 20 blocks of 4 never hold 16 sequences: the 16-row requirement is missed, so G2 is invalid.
    assert not r["forward_with_16"] and not c["ok"]


def resumed(e):
    return e["ev"] == "forward" and any(row[1] == "resume" for row in e["rows"])


def exact(trace, sent):
    return cov.check(trace, sent, "G2")["requirements"]["every_preemption_resumed_exactly"]


def test_tampered_resume_is_caught(pressure):
    trace, sent = pressure
    assert exact(trace, sent)
    # Same length, one wrong id: only an id-level check sees it.
    bad = copy.deepcopy(trace)
    e = next(e for e in bad if resumed(e))
    row = next(row for row in e["rows"] if row[1] == "resume")
    row[3][-1] = (row[3][-1] + 1) % 512
    assert not exact(bad, sent)
    # A dropped resume forward.
    assert not exact([e for e in trace if not resumed(e)], sent)
    # A resume forward whose step streamed nothing for it (its token record dropped).
    bad = copy.deepcopy(trace)
    e = next(e for e in bad if resumed(e))
    a = next(row[0] for row in e["rows"] if row[1] == "resume")
    out = next(t for t in bad if t["ev"] == "tokens" and t["step"] == e["step"])
    out["out"] = [x for x in out["out"] if x[0] != a]
    assert not exact(bad, sent)
    # preempt -> resume without a token -> preempt again -> resume with a token: the first
    # silent resume must not be hidden by the second.
    bad = copy.deepcopy(trace)
    e = next(e for e in bad if resumed(e))
    a = next(row[0] for row in e["rows"] if row[1] == "resume")
    out = next(t for t in bad if t["ev"] == "tokens" and t["step"] == e["step"])
    out["out"] = [x for x in out["out"] if x[0] != a]
    i = bad.index(out)
    again = {"ev": "preempt", "t_ns": 0, "step": e["step"] + 1, "arrival": a, "streamed": 1,
             "generated": [0], "released": 1}
    assert any("before its resume" in p["why"]
               for p in cov.resume_problems(bad[:i + 1] + [again] + bad[i + 1:]))
    # A preemption record whose tokens differ from what was streamed.
    bad = copy.deepcopy(trace)
    p = next(e for e in bad if e["ev"] == "preempt")
    p["generated"][0] += 1
    assert not exact(bad, sent)


def test_send_order_is_checked(pressure):
    trace, sent = pressure
    ok = cov.check(trace, sent, "G2")["requirements"]["streams_match_trace_in_send_order"]
    swapped = [sent[1], sent[0]] + sent[2:]
    if sent[0]["prompt_ids"] == sent[1]["prompt_ids"]:
        swapped = [sent[2]] + sent[1:2] + [sent[0]] + sent[3:]
    assert ok and not cov.check(trace, swapped, "G2")["requirements"][
        "streams_match_trace_in_send_order"]
    misread = [dict(sent[0], tokens=sent[0]["tokens"][:-1])] + sent[1:]
    assert not cov.check(trace, misread, "G2")["requirements"][
        "streams_match_trace_in_send_order"]
    unmatched = [dict(sent[0], t_submit=None)] + sent[1:]
    assert not cov.check(trace, unmatched, "G2")["requirements"]["streams_match_trace_in_send_order"]


def test_roomy_trace_has_no_preemption_and_g1_counts(lively, lively_cases):
    trace, sent = run_trace(lively, lively_cases, 240, 16)
    c = cov.check(trace, sent, "G1")
    assert c["requirements"]["zero_preemptions"]
    assert c["requirements"]["forward_with_2_or_more"]
    assert c["requirements"]["every_request_finished"]
    # 14 requests submitted at once all prefill together: nobody joins mid-flight, so G1's
    # 30-join floor is missed, as it should be for a run that never staggered.
    assert c["facts"]["joined_mid_flight"] < cov.G1_MIN_JOINS and not c["ok"]


def test_verdict_table():
    ok = {"requirements": {"a": True}}
    missed = {"requirements": {"a": False}}
    assert cov.verdict({"verdict": "pass"}, ok)["verdict"] == "PASS"
    assert cov.verdict({"verdict": "pass"}, missed)["verdict"] == "INVALID"
    # Correctness failures are never downgraded by missing coverage.
    v = cov.verdict({"verdict": "fail", "failures": ["x"]}, missed)
    assert v["verdict"] == "FAIL" and len(v["reasons"]) == 2
    # Validity first, with every reason kept.
    v = cov.verdict({"verdict": "invalid", "invalid": ["d7"], "failures": ["x"]}, missed)
    assert v["verdict"] == "INVALID" and len(v["reasons"]) == 3


def test_final_verdict_needs_validity_rules_and_mutation_score():
    from scripts import b1_batch_verdict as final

    b1 = {"batch_verdict": {"verdict": "PASS", "reasons": [], "provisional": True},
          "coverage": {"run": "G2"}, "batch": {"rules_sha": "a", "rules_sha_at_end": "a"},
          "tier": "strict"}
    gpu = {"gpu_name": final.GPU_NAME}
    ok = {**final.REGISTERED, "valid": True, "invalid_reasons": [], "git_sha": "c" * 40,
          "git_dirty": False, "dtype": "fp32", "environment_start": gpu, "environment_end": gpu}
    assert final.combine(b1, ok, (26, 26))["verdict"] == "PASS"
    # Invalid, incomplete or off-protocol records (no validity flag, 75 W, the wrong dtype).
    for bad in (dict(ok, invalid_reasons=["power"]), {}, dict(ok, git_dirty=True),
                dict(ok, git_sha=None), {k: v for k, v in ok.items() if k != "valid"},
                dict(ok, expected_power_limit_w=75.0), dict(ok, dtype="bf16"),
                dict(ok, preregistration_file="docs/prereg/B1.md"),
                dict(ok, environment_start={"gpu_name": "Fixture GPU"})):
        assert final.combine(b1, bad, (26, 26))["verdict"] == "INVALID", bad
    assert final.combine(b1, ok, None)["verdict"] == "INVALID"
    for batch in ({"rules_sha": "a", "rules_sha_at_end": "b"}, {}):
        assert final.combine(dict(b1, batch=batch), ok, (26, 26))["verdict"] == "INVALID"
    assert final.combine(b1, ok, (26, 26), mutants=["x"])["verdict"] == "INVALID"
    failed = dict(b1, batch_verdict={"verdict": "FAIL", "reasons": ["fail: x"],
                                     "provisional": True})
    v = final.combine(failed, dict(ok, invalid_reasons=["power"]), (26, 26))
    assert v["verdict"] == "INVALID" and "fail: x" in v["reasons"]
    assert final.mutation_score("x\nMutation score: 3/4\nMutation score: 26/27\n") == (26, 27)


def test_mutation_evidence_must_be_the_measured_code_and_kill_the_eos_mutants():
    from scripts import b1_batch_verdict as final

    names = sorted(p.stem for p in (final.ROOT / "tests" / "mutants").glob("[0-9]*-*.patch"))
    n = len(names)
    killed = "".join(f"Mutant tests/mutants/{m}.patch\nKILLED tests/mutants/{m}.patch: "
                     + ("test_b4_eos_and_length, test_b1_strict_cpu[batch-all]"
                        if m in final.EOS_MUTANTS else "t") + "\n" for m in names)
    log = f"Baseline {'a' * 40}\n{killed}Mutation score: {n}/{n}\n"
    # A mutant the runner marked INVALID (a timeout) was not tested.
    timed_out = log.replace(f"KILLED tests/mutants/{names[0]}.patch: t",
                            f"INVALID tests/mutants/{names[0]}.patch: timeout").replace(
                                f"{n}/{n}", f"{n - 1}/{n}")
    assert final.mutant_problems(timed_out, "b" * 40, lambda a, b: True)
    # A truncated score line, or one that disagrees with the run's own lines.
    assert final.mutant_problems(log[:-2], "b" * 40, lambda a, b: True)
    assert final.mutant_problems(log.replace(f"{n}/{n}", f"{n}/{n + 1}"), "b" * 40,
                                 lambda a, b: True)
    same = lambda a, b: True  # noqa: E731
    assert final.mutant_problems(log, "b" * 40, same) == []
    assert final.mutant_problems(log, "b" * 40, lambda a, b: False)
    assert final.mutant_problems(log.replace("Baseline", "Base"), "b" * 40, same)
    assert final.mutant_problems(log.replace("KILLED tests/mutants/24", "SURVIVED x"), "b" * 40,
                                 same)
    # An engine-only kill is not the /generate path B1-batch §6 (b) asks for.
    engine_only = log.replace(", test_b1_strict_cpu[batch-all]", "")
    assert len(final.mutant_problems(engine_only, "b" * 40, same)) == 3
    # A concatenated log: only the last run (the one naming the measured commit) counts.
    survived = "".join(f"SURVIVED tests/mutants/{m}.patch\n" for m in final.EOS_MUTANTS)
    two = f"{log}Baseline {'b' * 40}\n{survived}Mutation score: 23/26\n"
    problems = final.mutant_problems(two, "b" * 40, same)
    assert "exactly one complete run" in problems[0]
    assert sum("not killed through /generate" in p for p in problems) == 3
    assert final.mutation_score(two) == (23, 26)
    assert final.mutation_score(f"{log}Baseline {'b' * 40}\n") is None
    # A retry that died before printing anything, appended to a good run.
    assert final.mutant_problems(f"{log}Traceback ... OSError\n", "b" * 40, same)
    # A retry whose baseline failed has no score or kills of its own to borrow.
    retry = f"{log}INVALID baseline: worktree add failed\n"
    assert final.mutant_problems(retry, "b" * 40, same)
    assert final.mutation_score(retry) is None
    # A real commit pair: HEAD's code equals HEAD's.
    import subprocess

    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    assert final.mutant_problems(log.replace("a" * 40, head), head) == []


def test_finalizer_gives_a_skipped_workload_its_invalid_verdict(tmp_path):
    """A failed start check writes summary.json and never runs the workload: no b1.json."""
    from scripts import b1_batch_verdict as final
    from scripts import b1_run_support as support

    support.write_json(tmp_path / "summary.json", {"valid": False,
                                                   "invalid_reasons": ["start: AC offline"]})
    log = tmp_path / "mutants.txt"
    log.write_text("Mutation score: 26/26\n")
    final.main([str(tmp_path), "--mutants-log", str(log)])
    v = support.read_json(tmp_path / "verdict.json")
    assert v["verdict"] == "INVALID" and "measurement: start: AC offline" in v["reasons"]
    # No mutants log at all: still a verdict.
    (tmp_path / "verdict.json").unlink()
    final.main([str(tmp_path), "--mutants-log", str(tmp_path / "absent.log")])
    assert support.read_json(tmp_path / "verdict.json")["verdict"] == "INVALID"


def test_adr018_replaces_only_the_identity_clause():
    from scripts import b1_batch_verdict as final

    eos = ["fail: gate-00: EOS check failed: {'ok': False}", "fail: gate-18: EOS check failed: {}"]
    b1 = {"tier": "bf16", "summary": {"invalid": [], "epsilon": 1.9},
          "batch_verdict": {"verdict": "FAIL", "reasons": eos, "provisional": True}}
    packages = dict(final.PINNED_PACKAGES)
    good = {"captures_sha256": "c", "git_sha": "m", "git_dirty": False, "input_problems": [],
            "packages": packages,
            "summary": {"verdict": "pass", "failing": [], "epsilon": 1.9, "o_nonfinite": []}}
    bad_stream = {**good, "summary": {**good["summary"], "verdict": "fail",
                                      "failing": ["gate-00"]}}
    broken = {**good, "summary": {**good["summary"], "o_nonfinite": ["gate-3"]}}

    def run(b1=b1, judge=good, captures="c", invalid=()):
        provisional = (b1.get("batch_verdict") or {})
        result = {"verdict": "INVALID" if invalid else provisional.get("verdict"),
                  "reasons": list(provisional.get("reasons") or []), "invalid": list(invalid)}
        return final.apply_adr018(result, b1, judge, captures, "m", "2.15.0+cu132")["verdict"]

    def with_reasons(verdict, extra):
        return dict(b1, batch_verdict={"verdict": verdict, "provisional": True,
                                       "reasons": eos + extra})

    assert run() == "PASS"
    assert run(judge=None) == "INVALID"                          # the judge is required
    assert run(judge=bad_stream) == "FAIL"
    assert run(captures="other") == "INVALID"                    # another attempt's judge
    assert run(judge={**good, "summary": {**good["summary"], "epsilon": 2.1}}) == "INVALID"
    assert run(judge={**good, "git_sha": "x"}) == "INVALID"      # judged with other code
    assert run(judge={**good, "git_dirty": True}) == "INVALID"
    assert run(judge={**good, "input_problems": ["model"]}) == "INVALID"
    assert run(judge={**good, "packages": {**packages, "transformers": "5.27.0"}}) == "INVALID"
    assert run(judge={**good, "packages": {**packages, "torch": "2.16.0+cu132"}}) == "INVALID"
    assert run(judge={**good, "code_changed": True}) == "INVALID"
    result = {"verdict": "FAIL", "reasons": list(eos), "invalid": []}
    assert final.apply_adr018(result, b1, good, "c", "m", "2.15.0+cu132",
                              ["party E ran on None"])["verdict"] == "INVALID"
    assert run(judge=broken) == "INVALID"                        # a broken oracle
    assert run(b1=dict(b1, tier="strict")) == "FAIL"             # fp32 keeps §8 identity
    assert run(invalid=["power"]) == "INVALID"                   # the measurement first
    kept = final.apply_adr018({"verdict": "INVALID", "reasons": [], "invalid": ["power"]}, b1,
                              bad_stream, "c", "m", "2.15.0+cu132")
    assert kept["verdict"] == "INVALID" and any("gate-00" in r for r in kept["reasons"])
    assert not any("EOS check failed" in r for r in kept["reasons"])  # the replaced clause
    passed = dict(b1, batch_verdict={"verdict": "PASS", "reasons": [], "provisional": True})
    assert run(b1=passed) == "PASS"
    assert run(b1=passed, judge=None) == "INVALID"               # a PASS needs the judge too
    other = with_reasons("FAIL", ["fail: gate-03: divergence at step 4"])
    assert run(b1=other) == "FAIL"                               # any other failure stands
    assert run(b1=other, judge=broken) == "INVALID"              # but a broken judge first
    uncovered = with_reasons("INVALID", ["coverage missed: forward_with_16"])
    assert run(b1=uncovered) == "INVALID"                        # then coverage
    assert run(b1=uncovered, judge=bad_stream) == "FAIL"         # correctness before coverage
    attempt_invalid = with_reasons("INVALID", ["invalid: R non-finite"])
    assert run(b1=attempt_invalid) == "INVALID"


def test_adr018_applies_only_under_rules_that_carry_it_accepted():
    import subprocess

    from scripts import b1_batch_verdict as final

    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    text = (final.ROOT / "docs/prereg/B1-batch.md").read_text()
    assert final.adr018_in_force(head) == bool(final.ADR018_HEADING.search(text))
    assert not final.ADR018_HEADING.search("## Amendment (DRAFT, not in force) — ADR-018: x")
    assert final.ADR018_HEADING.search("## Amendment 2026-12-07 — ADR-018: x")
    assert not final.adr018_in_force(None)
    assert final.adr018_in_force("0" * 40) is None             # unreadable: rules unknown


def test_party_packages_are_checked(tmp_path):
    from scripts import b1_batch_verdict as final
    from scripts import b1_run_support as support

    for party in ("E", "R", "O"):
        (tmp_path / "parties" / party).mkdir(parents=True)
        support.write_json(tmp_path / "parties" / party / "packages.json", final.PINNED_PACKAGES)
    assert final.party_package_problems(tmp_path) == []
    (tmp_path / "parties" / "E" / "packages.json").unlink()
    support.write_json(tmp_path / "parties" / "E" / "packages.json",
                       {**final.PINNED_PACKAGES, "torch": "2.14.0"})
    assert final.party_package_problems(tmp_path)


def test_adr018_names_why_a_stream_fails():
    from scripts import b1_batch_verdict as final

    judge = {"summary": {"verdict": "fail", "failing": ["gate-01"]},
             "prompts": [{"prompt": "gate-01", "eos_ok": False, "failing": []}]}
    _, failing = final.eos_judge_problems(judge, None, None)
    assert "did not stop at its own first EOS" in failing[0]
