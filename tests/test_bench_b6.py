"""B6 analysis on synthetic traces, and the engine's ranges captured through its own thread."""


import pytest
from support import require_module

from bench import b6, sweep


def ev(cat, name, ts, dur, tid=1, corr=None):
    e = {"ph": "X", "cat": cat, "name": name, "ts": ts, "dur": dur, "tid": tid, "pid": 1}
    if corr is not None:
        e["args"] = {"correlation": corr}
    return e


def test_union_counts_overlap_once():
    assert b6.union_us([(0, 10), (5, 15), (20, 25)]) == 20
    assert b6.union_us([]) == 0


def test_breakdown_attributes_kernels_to_the_innermost_launching_range():
    events = [
        ev("user_annotation", "bellows.forward.mixed", 0, 100),
        ev("user_annotation", "bellows.seq.decode", 30, 10),     # one request's own work
        ev("user_annotation", "bellows.seq.prefill", 45, 10),
        ev("user_annotation", "bellows.sample", 100, 50),
        ev("user_annotation", "bellows.schedule", 200, 10),
        ev("cpu_op", "aten::sort", 202, 3),                      # nested in schedule
        ev("cpu_op", "aten::cat", 204, 4),                       # overlaps it: union 6
        ev("user_annotation", "other.range", 0, 1000),         # not ours: ignored
        ev("cuda_runtime", "cudaLaunchKernel", 10, 2, corr=1),
        ev("cuda_driver", "cuLaunchKernel", 20, 2, corr=2),      # driver launches count too
        ev("cuda_runtime", "cudaLaunchKernel", 110, 2, corr=3),
        ev("cuda_runtime", "cudaLaunchKernel", 500, 2, corr=4),  # outside every bellows range
        ev("cuda_runtime", "cudaLaunchKernel", 30, 2, tid=9, corr=5),  # another thread
        ev("cuda_runtime", "cudaLaunchKernel", 32, 2, corr=6),   # inside seq.decode
        ev("cuda_runtime", "cudaLaunchKernel", 50, 2, corr=7),   # inside seq.prefill
        ev("cuda_runtime", "cudaLaunchKernel", 60, 2, corr=8),   # back in the shared forward
        ev("kernel", "gemm", 15, 40, tid=7, corr=1),
        ev("kernel", "gemm", 40, 40, tid=7, corr=2),   # overlaps the first: union 65
        ev("gpu_memcpy", "DtoH", 115, 5, tid=7, corr=3),
        ev("kernel", "x", 600, 7, tid=7, corr=4),
        ev("kernel", "y", 700, 3, tid=7, corr=5),
        ev("kernel", "z", 800, 1, tid=7, corr=99),     # no launch record
        ev("kernel", "attn", 900, 4, tid=7, corr=6),
        ev("kernel", "attn", 910, 6, tid=7, corr=7),
        ev("kernel", "o", 920, 2, tid=7, corr=8),
    ]
    b = b6.breakdown(events)
    assert b["device_ms"] == {"mixed": 0.067, "decode": 0.004, "prefill": 0.006,
                              "sample": 0.005, "unattributed": 0.011}
    assert b["device_union_ms"] == pytest.approx(0.093)
    assert b["device_events"] == 9 and b["device_events_correlated"] == 8
    assert b["host_ms"]["bellows.schedule"] == 0.01
    assert b["host_schedule_self_ms"] == pytest.approx(0.004)
    row = b6.sample_row(b, 5.0)["metrics"]
    assert row["device_schedule_ms"] == 0.0 and row["device_mixed_ms"] == 0.067
    assert row["device_unattributed_fraction"] == pytest.approx(0.011 / 0.093)
    assert len(row) == 3 + 2 * 6 + 5


def test_pure_steps_keep_their_role_inside_and_outside_seq_ranges():
    assert b6.category("bellows.forward.decode") == "decode"
    assert b6.category("bellows.seq.decode") == "decode"
    assert b6.category("bellows.forward.mixed") == "mixed"
    assert b6.category("bellows.schedule") == "schedule"
    assert b6.category(None) == "unattributed"


def test_profiled_cohort_on_cpu_sees_the_engine_ranges(tiny_checkpoint, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("uvicorn")
    pytest.importorskip("httpx")
    qwen3 = require_module("bellows.model.qwen3")
    from bellows.kv.allocator import KVPool
    from bench.b9 import serve
    from fakes import IdCodec

    codec = IdCodec()
    monkeypatch.setattr(sweep, "PROMPT", codec.decode([5] * 8))
    monkeypatch.setattr(sweep, "PROMPT_IDS", (5,) * 8)
    monkeypatch.setattr(sweep, "OUTPUT_TOKENS", 12)
    monkeypatch.setattr(sweep, "REQUESTS", 8)
    monkeypatch.setattr(sweep, "MAX_CONTEXT", 32)
    monkeypatch.setattr(sweep, "MAX_BATCH", 4)
    monkeypatch.setattr(b6, "LEVEL", 4)
    model = qwen3.load(tiny_checkpoint, dtype=torch.float32)
    pool = KVPool(model.config, 32, block_size=4, dtype=model.dtype, device="cpu")
    engine = sweep.build_engine("continuous", model, pool, set())
    engine.start()
    url, server, thread, sock = serve(engine, codec)
    try:
        b, window = b6.profiled_cohort(engine, url, tmp_path / "t.json", cuda=False, window=3,
                                       full=2)
    finally:
        server.should_exit = True
        thread.join(30)
        sock.close()
        engine.stop()
    assert window["ms"] > 0 and window["steps"] == 3     # exact: the engine's hook ends it
    assert window["first_step"] + window["steps"] < engine.stats["steps"]  # a window, not all
    assert engine.on_step is None
    counts = b["host_range_counts"]
    assert counts["bellows.schedule"] == counts["bellows.sample"] == 3
    assert sum(v for k, v in counts.items() if k.startswith("bellows.forward.")) == 3
    # Per-request ranges exist only while profiling: 2 layers x (gather, attend, write) x rows.
    assert any(k.startswith("bellows.seq.") for k in counts)


def test_window_whose_last_step_drains_the_cohort_still_closes(tiny_checkpoint, monkeypatch,
                                                               tmp_path):
    """Review round 2: one request, 4 tokens = 4 steps; the window opens at the end of step 1 and
    its 3rd step is the cohort's last, after which the engine is idle."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("uvicorn")
    pytest.importorskip("httpx")
    qwen3 = require_module("bellows.model.qwen3")
    from bellows.kv.allocator import KVPool
    from bench.b9 import serve
    from fakes import IdCodec

    codec = IdCodec()
    monkeypatch.setattr(sweep, "PROMPT", codec.decode([5] * 8))
    monkeypatch.setattr(sweep, "PROMPT_IDS", (5,) * 8)
    monkeypatch.setattr(sweep, "OUTPUT_TOKENS", 4)
    monkeypatch.setattr(sweep, "REQUESTS", 1)
    monkeypatch.setattr(sweep, "MAX_CONTEXT", 32)
    monkeypatch.setattr(b6, "LEVEL", 1)
    model = qwen3.load(tiny_checkpoint, dtype=torch.float32)
    pool = KVPool(model.config, 32, block_size=4, dtype=model.dtype, device="cpu")
    engine = sweep.build_engine("continuous", model, pool, set())
    engine.start()
    url, server, thread, sock = serve(engine, codec)
    try:
        b, window = b6.profiled_cohort(engine, url, tmp_path / "t.json", cuda=False, window=3,
                                       full=1)
    finally:
        server.should_exit = True
        thread.join(30)
        sock.close()
        engine.stop()
    assert window["first_step"] == 1 and window["steps"] == 3 and engine.stats["steps"] == 4
    assert b["host_range_counts"]["bellows.schedule"] == 3


def test_run_on_engine_thread_returns_and_reraises(tiny_checkpoint):
    torch = pytest.importorskip("torch")
    qwen3 = require_module("bellows.model.qwen3")
    import threading

    from bellows.kv.allocator import KVPool

    model = qwen3.load(tiny_checkpoint, dtype=torch.float32)
    pool = KVPool(model.config, 8, block_size=4, dtype=model.dtype, device="cpu")
    engine = sweep.build_engine("continuous", model, pool, set())
    engine.start()
    try:
        assert engine.run_on_engine_thread(lambda: threading.current_thread().name) == \
            "bellows-batch-engine"
        with pytest.raises(KeyError):
            engine.run_on_engine_thread(lambda: {}["x"])
        assert engine.is_alive()   # the error went to the caller, not the engine
    finally:
        engine.stop()
    with pytest.raises(RuntimeError):
        engine.run_on_engine_thread(lambda: None)


def test_run_on_engine_thread_never_reports_an_unrun_call_as_done(tiny_checkpoint):
    """Review of PR 3: a call discarded at shutdown, or one the caller gave up on, must
    not look like a successful None, and an abandoned call must not run late."""
    torch = pytest.importorskip("torch")
    qwen3 = require_module("bellows.model.qwen3")
    import threading

    from bellows.kv.allocator import KVPool

    model = qwen3.load(tiny_checkpoint, dtype=torch.float32)
    pool = KVPool(model.config, 8, block_size=4, dtype=model.dtype, device="cpu")
    engine = sweep.build_engine("continuous", model, pool, set())
    engine.start()
    gate, ran = threading.Event(), []
    blocker = threading.Thread(target=engine.run_on_engine_thread, args=(gate.wait,))
    blocker.start()                      # holds the engine thread inside a call
    try:
        with pytest.raises(TimeoutError, match="will not run"):
            engine.run_on_engine_thread(lambda: ran.append("late"), timeout=0.2)
    finally:
        gate.set()
        blocker.join(30)
    engine.run_on_engine_thread(lambda: None)   # FIFO: the abandoned call has been taken by now
    assert engine.is_alive() and ran == []      # and skipped, not run late
    # A control the engine discards at shutdown (_cancel_all) only has `done` set: simulate that.
    real_put = engine._inbox.put
    engine._inbox.put = lambda item: item.done.set()
    try:
        with pytest.raises(RuntimeError, match="stopped before running"):
            engine.run_on_engine_thread(lambda: ran.append("discarded"))
    finally:
        engine._inbox.put = real_put
    engine.stop()
    assert ran == []


def test_run_on_engine_thread_from_the_engine_thread_runs_inline(tiny_checkpoint):
    """Review round 3: a nested call must not queue behind itself until the timeout."""
    torch = pytest.importorskip("torch")
    qwen3 = require_module("bellows.model.qwen3")
    from bellows.kv.allocator import KVPool

    model = qwen3.load(tiny_checkpoint, dtype=torch.float32)
    pool = KVPool(model.config, 8, block_size=4, dtype=model.dtype, device="cpu")
    engine = sweep.build_engine("continuous", model, pool, set())
    engine.start()
    try:
        assert engine.run_on_engine_thread(
            lambda: engine.run_on_engine_thread(lambda: 7, timeout=1), timeout=5) == 7
    finally:
        engine.stop()
