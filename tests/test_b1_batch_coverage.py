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
        for r in reqs:
            while not isinstance(r.events.get(timeout=60), engine_mod.Done):
                pass
    finally:
        eng.stop()
    return eng.trace, [p for p, _ in cases for _ in range(2)]


@pytest.fixture(scope="module")
def lively(lively_checkpoint):
    return qwen3.load(lively_checkpoint, dtype=torch.float32)


@pytest.fixture(scope="module")
def pressure(lively, lively_cases):
    return run_trace(lively, lively_cases, 20, 16)


def test_pressure_trace_meets_g2_except_full_batch(pressure):
    trace, prompts = pressure
    c = cov.check(trace, prompts, "G2")
    r = c["requirements"]
    assert r["at_least_one_preemption"] and r["every_preemption_resumed_exactly"]
    assert r["every_victim_finished"] and r["every_request_finished"]
    assert r["prompt_lengths_match"]
    # 20 blocks of 4 never hold 16 sequences: the 16-row requirement is missed, so G2 is invalid.
    assert not r["forward_with_16"] and not c["ok"]


def test_tampered_resume_is_caught(pressure):
    trace, prompts = pressure
    bad = copy.deepcopy(trace)
    for e in bad:
        if e["ev"] == "forward" and any(k == "resume" for _, k, _ in e["rows"]):
            e["rows"] = [[a, k, f + 1 if k == "resume" else f] for a, k, f in e["rows"]]
            break
    assert not cov.check(bad, prompts, "G2")["requirements"]["every_preemption_resumed_exactly"]
    dropped = [e for e in trace
               if not (e["ev"] == "forward" and any(k == "resume" for _, k, _ in e["rows"]))]
    assert not cov.check(dropped, prompts, "G2")["requirements"][
        "every_preemption_resumed_exactly"]


def test_roomy_trace_has_no_preemption_and_g1_counts(lively, lively_cases):
    trace, prompts = run_trace(lively, lively_cases, 240, 16)
    c = cov.check(trace, prompts, "G1")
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
