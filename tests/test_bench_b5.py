"""bench/b5.py's analysis (B5.md §3–§5) on a real CPU batch-engine trace and on tampered copies.

The cohort here is smaller than the registered 12 × 4 (the lively tiny model, block size 4), so
the test sets the module's client counts to match; the checks themselves are the registered ones.
"""

import copy
import time

import pytest
from support import require_module

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")
qwen3 = require_module("bellows.model.qwen3")
batch_mod = require_module("bellows.batch_engine")
engine_mod = require_module("bellows.engine")
from bellows.kv.allocator import KVPool  # noqa: E402

from bench import b5  # noqa: E402

N = 32


@pytest.fixture(scope="module")
def cohort(lively_checkpoint, lively_cases):
    model = qwen3.load(lively_checkpoint, dtype=torch.float32)
    pool = KVPool(model.config, 20, block_size=4, dtype=torch.float32, device="cpu")
    eng = batch_mod.BatchEngine(model, max_len=128, eos_ids=(), kv_pool=pool, max_batch=16,
                                trace=True)
    eng.start()
    try:
        submitted = []
        for k, (p, _) in enumerate(lively_cases[:6]):
            t_send = time.perf_counter_ns()
            submitted.append((k, t_send, eng.submit(p, N, ignore_eos=True)))
        requests = []
        for k, t_send, r in submitted:
            tokens = []
            while not isinstance(event := r.events.get(timeout=60), engine_mod.Done):
                tokens.append(event.token_id)
            final = {"reason": event.reason, "num_tokens": len(tokens),
                     "timing": {"t_submit": event.t_submit}}
            requests.append({"client": k, "k": 0, "max_new_tokens": N, "tokens": tokens,
                             "final": final, "problem": None, "t_send_ns": t_send,
                             "t_eof_ns": time.perf_counter_ns(), "valid": True,
                             "prompt_ids_ok": True})
    finally:
        eng.stop()
    return eng.trace, requests


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(b5, "CLIENTS", 6)
    monkeypatch.setattr(b5, "REQUESTS_PER_CLIENT", 1)
    monkeypatch.setattr(b5, "BLOCK_SIZE", 4)


def test_real_trace_is_bounded_and_preempted(cohort, small):
    trace, requests = cohort
    a = b5.analyze(trace, copy.deepcopy(requests))
    assert a["failures"] == [] and a["preemption_exercised"] and a["preemptions"] > 0
    assert len(a["request_total_wait_ms"]) == 6 and a["max_wait_ms"] > 0


def test_overtaken_head_fails(cohort, small):
    trace, requests = cohort
    bad = copy.deepcopy(trace)
    d = next(e for e in bad if e["ev"] == "decision" and len(e["waiting"]) >= 2
             and e["admitted"])
    d["admitted"] = [d["waiting"][1]]
    assert any("out of order" in f for f in b5.analyze(bad, copy.deepcopy(requests))["failures"])


def test_eligible_head_left_waiting_fails(cohort, small):
    trace, requests = cohort
    bad = copy.deepcopy(trace)
    d = next(e for e in bad if e["ev"] == "decision" and e["at_stop"]["head"] is not None
             and not e["preempted"])
    d["at_stop"] |= {"running_count": 0, "budget_left": 10**6, "free_blocks": 10**6}
    assert any("passed over" in f for f in b5.analyze(bad, copy.deepcopy(requests))["failures"])


def test_unmatched_or_short_stream_fails(cohort, small):
    trace, requests = cohort
    reqs = copy.deepcopy(requests)
    reqs[0]["final"]["timing"]["t_submit"] = -1.0
    reqs[1]["tokens"] = reqs[1]["tokens"][:-1]
    failures = b5.analyze(trace, reqs)["failures"]
    assert any("0 arrivals match" in f for f in failures)
    assert any("client read" in f for f in failures)
