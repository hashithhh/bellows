"""Contract tests for src/bellows/batch_engine.py (spec: docs/specs/scheduler.md).

Token-level checks use the lively tiny model (conftest.py): its oracle greedy tokens have margins
of at least 100x the tolerance, so a batched forward's fp32 rounding cannot flip them, and an engine
that feeds the wrong token or mixes up sequences fails.
"""

import threading
import time

import pytest
from support import require_module

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")
qwen3 = require_module("bellows.model.qwen3")
engine_mod = require_module("bellows.engine")
batch_mod = require_module("bellows.batch_engine")
allocator = require_module("bellows.kv.allocator")

TIMEOUT = 60
STEPS = 32  # LIVELY_STEPS


def drain(request, timeout=TIMEOUT):
    tokens = []
    while True:
        event = request.events.get(timeout=timeout)
        if isinstance(event, engine_mod.Done):
            break
        assert isinstance(event, engine_mod.Token), event
        tokens.append(event.token_id)
    time.sleep(0.02)
    assert request.events.empty(), "events after Done"
    return tokens, event


@pytest.fixture(scope="module")
def lively(lively_checkpoint):
    return qwen3.load(lively_checkpoint, dtype=torch.float32)


def make(model, blocks, *, max_batch=16, max_len=128, eos_ids=(), trace=True, **kw):
    pool = allocator.KVPool(model.config, blocks, block_size=16, dtype=torch.float32,
                            device="cpu")
    eng = batch_mod.BatchEngine(model, max_len=max_len, eos_ids=eos_ids, kv_pool=pool,
                                max_batch=max_batch, trace=trace, **kw)
    eng.start()
    return eng


def forwards(eng):
    return [e for e in eng.trace if e["ev"] == "forward"]


def test_b1_concurrent_requests_match_oracle_and_share_forwards(lively, lively_cases):
    """Every lively case submitted at once (twice each, different lengths, so sequences finish at
    different steps and waiting ones join running ones): each stream equals the oracle's greedy
    tokens, and forwards really carried several sequences, mixing prefill and decode."""
    eng = make(lively, 64, max_batch=4)
    try:
        cases = [(p, out) for p, out in lively_cases for _ in range(2)]
        lengths = [8 + (5 * j) % (STEPS - 7) for j in range(len(cases))]
        reqs = [(eng.submit(p, n, ignore_eos=True), out[:n])
                for (p, out), n in zip(cases, lengths)]
        for req, out in reqs:
            tokens, done = drain(req)
            assert done.reason == "length" and tokens == out
        rows = [f["rows"] for f in forwards(eng)]
        assert max(len(r) for r in rows) == 4
        assert any({k for _, k, _ in r} >= {"prefill", "decode"} for r in rows)
        assert eng.stats["preemptions"] == 0
        assert eng.pool.allocator.num_free == 64
    finally:
        eng.stop()


def test_b2_joins_mid_flight(lively, lively_cases):
    """A request submitted while another runs joins its forwards without disturbing either."""
    eng = make(lively, 64)
    try:
        (p0, out0), (p1, out1) = lively_cases[0], lively_cases[3]
        first = eng.submit(p0, STEPS, ignore_eos=True)
        assert isinstance(first.events.get(timeout=TIMEOUT), engine_mod.Token)
        second = eng.submit(p1, STEPS, ignore_eos=True)
        t1, _ = drain(second)
        t0, _ = drain(first)
        assert [out0[0]] + t0 == out0 and t1 == out1
        joined = [f for f in forwards(eng)
                  if len(f["rows"]) == 2 and {k for _, k, _ in f["rows"]} == {"prefill", "decode"}]
        assert joined, "the second request never shared a forward with the first"
    finally:
        eng.stop()


def test_b3_preemption_recomputes_and_stays_correct(lively, lively_cases):
    """A pool far smaller than the demand forces preemption; streams still equal the oracle, every
    victim resumes with prompt + streamed tokens, and the pool ends empty."""
    eng = make(lively, 8, max_batch=16)
    try:
        reqs = [(eng.submit(p, STEPS, ignore_eos=True), p, out) for p, out in lively_cases]
        for req, _, out in reqs:
            tokens, done = drain(req)
            assert done.reason == "length" and tokens == out
        assert eng.stats["preemptions"] > 0
        prompt_len = {}
        for e in eng.trace:
            if e["ev"] == "arrive":
                prompt_len[e["arrival"]] = e["prompt_len"]
        pending = {}
        for e in eng.trace:
            if e["ev"] == "preempt":
                # B1-batch §4: each preemption has its own resume before the next one or Done.
                assert e["arrival"] not in pending, "preempted again before resuming"
                assert e["streamed"] >= 1 and e["released"] >= 1
                pending[e["arrival"]] = e["streamed"]
            elif e["ev"] == "finish":
                assert e["arrival"] not in pending, "finished without resuming"
            elif e["ev"] == "forward":
                for arrival, kind, fed in e["rows"]:
                    if kind == "resume":
                        assert fed == prompt_len[arrival] + pending.pop(arrival)
        assert not pending, f"victims never resumed: {pending}"
        assert eng.pool.allocator.num_free == 8
    finally:
        eng.stop()


def test_b4_eos_and_length(lively, lively_cases):
    prompt, out = lively_cases[2]
    eos = out[5]
    k = out.index(eos)                     # first occurrence: the stream stops right after it
    eng = make(lively, 64, eos_ids={eos})
    try:
        tokens, done = drain(eng.submit(prompt, STEPS))
        assert tokens == out[:k + 1] and done.reason == "eos"
        tokens, done = drain(eng.submit(prompt, 3))
        assert tokens == out[:3] or (eos in out[:3] and done.reason == "eos")
        tokens, done = drain(eng.submit(prompt, STEPS, ignore_eos=True))
        assert tokens == out and done.reason == "length"
    finally:
        eng.stop()


def test_b5_one_thread_owns_the_model(lively, lively_cases, monkeypatch):
    seen = set()
    real = lively.forward_batch

    def spy(*args, **kwargs):
        seen.add(threading.get_ident())
        return real(*args, **kwargs)

    monkeypatch.setattr(lively, "forward_batch", spy)
    eng = make(lively, 64)
    try:
        reqs = [eng.submit(p, 4, ignore_eos=True) for p, _ in lively_cases]
        for r in reqs:
            drain(r)
        assert len(seen) == 1 and threading.get_ident() not in seen
    finally:
        eng.stop()


def test_b6_forward_error_fails_its_step_only(lively, lively_cases, monkeypatch):
    real = lively.forward_batch
    calls = {"n": 0}

    def flaky(batch):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return real(batch)

    monkeypatch.setattr(lively, "forward_batch", flaky)
    eng = make(lively, 64)
    try:
        _, done = drain(eng.submit(lively_cases[0][0], 4, ignore_eos=True))
        assert done.reason == "error" and "boom" in done.error
        assert eng.pool.allocator.num_free == 64
        prompt, out = lively_cases[1]
        tokens, done = drain(eng.submit(prompt, STEPS, ignore_eos=True))
        assert done.reason == "length" and tokens == out
    finally:
        eng.stop()


def test_b7_submit_validates_and_stop_cancels(lively, lively_cases):
    eng = make(lively, 4, max_len=128)
    with pytest.raises(ValueError, match="blocks"):
        eng.submit([1] * 60, 10)               # 70 tokens = 5 blocks > 4: would wait forever
    with pytest.raises(ValueError):
        eng.submit([], 4)
    with pytest.raises(ValueError):
        eng.submit([1], 0)
    reqs = [eng.submit(p, STEPS, ignore_eos=True) for p, _ in lively_cases[:3]]
    eng.stop()
    assert not eng.is_alive()
    reasons = {drain(r)[1].reason for r in reqs}
    assert reasons <= {"length", "cancelled"}
    with pytest.raises(RuntimeError):
        eng.submit([1], 1)


def test_b8_timing_order(lively, lively_cases):
    eng = make(lively, 64)
    try:
        _, done = drain(eng.submit(lively_cases[0][0], 4, ignore_eos=True))
        assert done.t_submit <= done.t_first_token <= done.t_done
    finally:
        eng.stop()
