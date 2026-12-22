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
        assert any({row[1] for row in r} >= {"prefill", "decode"} for r in rows)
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
                  if len(f["rows"]) == 2 and {r[1] for r in f["rows"]} == {"prefill", "decode"}]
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
        prompt = {}
        emitted = {}
        for e in eng.trace:
            if e["ev"] == "arrive":
                prompt[e["arrival"]] = e["prompt"]
        pending = {}
        for e in eng.trace:
            if e["ev"] == "preempt":
                # B1-batch §4: each preemption has its own resume before the next one or Done.
                assert e["arrival"] not in pending, "preempted again before resuming"
                assert e["streamed"] >= 1 and e["released"] >= 1
                assert e["generated"] == emitted[e["arrival"]]
                pending[e["arrival"]] = e["generated"]
            elif e["ev"] == "finish":
                assert e["arrival"] not in pending, "finished without resuming"
            elif e["ev"] == "tokens":
                for arrival, token in e["out"]:
                    emitted.setdefault(arrival, []).append(token)
            elif e["ev"] == "forward":
                for arrival, kind, fed, ids in e["rows"]:
                    assert fed == len(ids)
                    if kind == "resume":
                        # Token for token, not only the count: prompt + what it had streamed.
                        assert ids == prompt[arrival] + pending.pop(arrival)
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
        # EOS on the last allowed token: EOS wins over length, as in the sequential engine.
        tokens, done = drain(eng.submit(prompt, k + 1))
        assert tokens == out[:k + 1] and done.reason == "eos"
        # One short of EOS: length.
        tokens, done = drain(eng.submit(prompt, k))
        assert tokens == out[:k] and done.reason == "length"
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


def test_b9_caller_cannot_change_a_queued_request(lively, lively_cases, monkeypatch):
    """submit hands the worker its own copy of everything it validated: editing the returned
    request while it waits in the inbox changes nothing."""
    (prompt, out) = lively_cases[0]
    eng = make(lively, 64)
    gate = threading.Event()
    real_take = eng._take
    monkeypatch.setattr(eng, "_take", lambda item: gate.wait(TIMEOUT) and real_take(item))
    try:
        req = eng.submit(prompt, 3, ignore_eos=True)
        req.prompt_ids.extend([1] * 500)
        req.prompt_ids[0] = 2
        req.max_new_tokens = STEPS
        req.ignore_eos = False
        gate.set()
        tokens, done = drain(req)
        assert done.reason == "length" and tokens == out[:3]
    finally:
        gate.set()
        eng.stop()


def test_b10_wrong_logits_shape_fails_the_step(lively, lively_cases, monkeypatch):
    real = lively.forward_batch
    calls = {"n": 0}

    def short(batch):
        calls["n"] += 1
        logits = real(batch)
        return logits[1:] if calls["n"] == 1 else logits

    monkeypatch.setattr(lively, "forward_batch", short)
    eng = make(lively, 64)
    try:
        _, done = drain(eng.submit(lively_cases[0][0], 4, ignore_eos=True))
        assert done.reason == "error" and "shape" in done.error
        assert eng.pool.allocator.num_free == 64 and eng.is_alive()
        prompt, out = lively_cases[1]
        tokens, done = drain(eng.submit(prompt, STEPS, ignore_eos=True))
        assert done.reason == "length" and tokens == out
    finally:
        eng.stop()


def boom(*_):
    raise RuntimeError("scheduler bug")


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("where", ["schedule", "add"])
def test_b11_dead_worker_answers_everyone_and_closes(lively, lively_cases, monkeypatch, where):
    """Wherever the worker dies, even with a request off the inbox but not yet in the scheduler
    ("add"), every accepted request gets a Done and admission closes."""
    eng = make(lively, 64)
    try:
        monkeypatch.setattr(eng.scheduler, where, boom)
        reqs = [eng.submit(p, 4, ignore_eos=True) for p, _ in lively_cases[:3]]
        for r in reqs:
            _, done = drain(r)
            assert done.reason == "error" and "scheduler bug" in done.error
        eng._thread.join(TIMEOUT)
        assert not eng.is_alive()
        with pytest.raises(RuntimeError):
            eng.submit(lively_cases[0][0], 1)
    finally:
        eng.stop()


def test_b12_busy_inbox_does_not_hold_back_the_running_step(lively, lively_cases, monkeypatch):
    """While a sequence runs, a producer refills the inbox as fast as the worker drains it. The
    worker must still run its next step after taking only what was queued when its turn began:
    with an unbounded drain it would take all 200 refills first. The worker is held inside its
    first step while the refill and its trigger are installed, so the order is deterministic."""
    eng = make(lively, 64, max_batch=1)
    prompt = lively_cases[0][0]
    entered, release = threading.Event(), threading.Event()
    real_step = eng._step
    calls = {"n": 0}
    extra = {"left": 200}

    def gated():
        calls["n"] += 1
        if calls["n"] == 1:
            entered.set()
            release.wait(TIMEOUT)
        elif calls["n"] == 2:
            # Read at entry to the second step: later turns keep consuming refills while the
            # test thread reads tokens, so a live read would race the correct worker.
            extra["at_second_step"] = extra["left"]
        real_step()

    monkeypatch.setattr(eng, "_step", gated)
    try:
        first = eng.submit(prompt, STEPS, ignore_eos=True)
        assert entered.wait(TIMEOUT)          # the worker took `first` and is about to step
        inbox = eng._inbox
        real_get = inbox.get_nowait

        def refilling():
            item = real_get()
            if item is not batch_mod._STOP and extra["left"] > 0:
                extra["left"] -= 1
                request = batch_mod.BatchRequest(10_000 + extra["left"], list(prompt), 1, True,
                                                 time.perf_counter())
                with eng._lock:
                    eng._queued += 1                 # as submit() counts it
                inbox.put((request, tuple(prompt), 1, True, time.perf_counter_ns()))
            return item

        inbox.get_nowait = refilling
        eng.submit(prompt, 1, ignore_eos=True)       # queued while the worker is held
        release.set()
        for _ in range(2):                           # its first step, then the step after a drain
            assert isinstance(first.events.get(timeout=TIMEOUT), engine_mod.Token)
        assert extra["at_second_step"] > 150, "the worker drained the busy inbox before stepping"
    finally:
        release.set()
        eng.stop()


def test_b13_trace_times_mark_preemption_and_forward_call(lively, lively_cases):
    """B5 §4: a preemption's t_ns is when schedule() preempted it, before that step's forward;
    every forward's t_ns is taken just before the forward call, after its decision record."""
    eng = make(lively, 8, max_batch=16)
    try:
        for r in [eng.submit(p, STEPS, ignore_eos=True) for p, _ in lively_cases]:
            drain(r)
        trace = eng.trace
        assert any(e["ev"] == "preempt" for e in trace)
        forward_t = {e["step"]: e["t_ns"] for e in trace if e["ev"] == "forward"}
        decisions = [e for e in trace if e["ev"] == "decision"]
        for e in trace:
            if e["ev"] == "preempt":
                assert e["t_ns"] <= forward_t[e["step"]]
        assert all(d["t_ns"] <= f for d, f in zip(decisions, forward_t.values()))
    finally:
        eng.stop()


def test_b14_changing_the_returned_id_cannot_duplicate_done(lively, lively_cases):
    eng = make(lively, 64)
    req = eng.submit(lively_cases[0][0], 2, ignore_eos=True)
    req.id = 12345
    _, done = drain(req)
    eng.stop()
    time.sleep(0.05)
    assert done.reason == "length" and req.events.empty()


def test_b15_static_mode_never_mixes_prefill_into_a_running_batch(lively, lively_cases):
    """4.2 baseline: same streams as continuous, but no forward has both a prefill and a decode
    row (a batch forms only after the previous one drained) and a batch fills up to max_batch."""
    eng = make(lively, 64, max_batch=4, static=True)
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
        assert not any({row[1] for row in r} >= {"prefill", "decode"} for r in rows)
        assert eng.pool.allocator.num_free == 64
    finally:
        eng.stop()


def gated_forward(model, monkeypatch):
    """forward_batch that waits for `gate` on its first call and reports `entered`."""
    real = model.forward_batch
    gate, entered = threading.Event(), threading.Event()

    def gated(batch):
        entered.set()
        gate.wait(TIMEOUT)
        return real(batch)

    monkeypatch.setattr(model, "forward_batch", gated)
    return gate, entered


def test_b16_ttft_metric_uses_the_engines_submit_time(lively, lively_cases, monkeypatch):
    """Review of PR 3: the TTFT histogram must not read the caller's mutable request."""
    gate, entered = gated_forward(lively, monkeypatch)
    eng = make(lively, 64)
    try:
        req = eng.submit(lively_cases[0][0], 3, ignore_eos=True)
        assert entered.wait(TIMEOUT)
        req.t_submit = "not a time"            # a caller edit while the forward runs
        gate.set()
        tokens, done = drain(req)
        assert done.reason == "length" and len(tokens) == 3
        text = eng.metrics.render()
        assert "bellows_engine_time_to_first_token_seconds_count 1" in text
        ttft_sum = float(text.split("bellows_engine_time_to_first_token_seconds_sum ")[1].split()[0])
        assert 0 <= ttft_sum < TIMEOUT
    finally:
        gate.set()
        eng.stop()


def gauges(eng):
    out = {}
    for line in eng.metrics.render().splitlines():
        if line.startswith(("bellows_queue_depth ", "bellows_scheduler_batch_size ",
                            "bellows_kv_cache_utilization_ratio ")):
            name, value = line.split()
            out[name] = float(value)
    return out


def test_b17_failed_step_leaves_idle_gauges(lively, lively_cases, monkeypatch):
    monkeypatch.setattr(lively, "forward_batch", lambda batch: (_ for _ in ()).throw(
        RuntimeError("boom")))
    eng = make(lively, 64)
    try:
        _, done = drain(eng.submit(lively_cases[0][0], 4, ignore_eos=True))
        assert done.reason == "error"
        assert gauges(eng) == {"bellows_queue_depth": 0.0, "bellows_scheduler_batch_size": 0.0,
                               "bellows_kv_cache_utilization_ratio": 0.0}
    finally:
        eng.stop()


def test_b18_queue_depth_counts_requests_not_control_calls(lively, lively_cases, monkeypatch):
    gate, entered = gated_forward(lively, monkeypatch)
    eng = make(lively, 64)
    try:
        req = eng.submit(lively_cases[0][0], 1, ignore_eos=True)   # one step: the last
        assert entered.wait(TIMEOUT)
        caller = threading.Thread(target=eng.run_on_engine_thread, args=(lambda: None,))
        caller.start()
        time.sleep(0.05)                       # the control call waits in the inbox
        gate.set()
        drain(req)
        caller.join(TIMEOUT)
        assert gauges(eng)["bellows_queue_depth"] == 0.0
    finally:
        gate.set()
        eng.stop()


def test_b19_stopped_engine_reports_idle_gauges(lively, lively_cases, monkeypatch):
    """Review round 2: stop() with requests in flight must not leave /metrics showing them."""
    gate, entered = gated_forward(lively, monkeypatch)
    eng = make(lively, 64)
    try:
        running = eng.submit(lively_cases[0][0], 4, ignore_eos=True)
        assert entered.wait(TIMEOUT)
        queued = eng.submit(lively_cases[1][0], 4, ignore_eos=True)   # waits in the inbox
    finally:
        eng._stopping.set()
        gate.set()
        eng.stop()
    for r in (running, queued):
        drain(r)
    assert gauges(eng) == {"bellows_queue_depth": 0.0, "bellows_scheduler_batch_size": 0.0,
                           "bellows_kv_cache_utilization_ratio": 0.0}


def test_b20_on_step_runs_after_every_step_and_a_failing_hook_is_dropped(lively, lively_cases):
    eng = make(lively, 64)
    seen = []
    try:
        eng.run_on_engine_thread(lambda: setattr(eng, "on_step", lambda e: seen.append(
            e.stats["steps"])))
        tokens, _ = drain(eng.submit(lively_cases[0][0], 3, ignore_eos=True))
        assert seen == [1, 2, 3]                 # at the end of each of the 3 steps

        def bad(e):
            raise ValueError("hook")
        eng.run_on_engine_thread(lambda: setattr(eng, "on_step", bad))
        tokens, done = drain(eng.submit(lively_cases[1][0], 3, ignore_eos=True))
        assert done.reason == "length" and len(tokens) == 3
        assert eng.on_step is None and isinstance(eng.on_step_error, ValueError)
    finally:
        eng.stop()
