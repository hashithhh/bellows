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
        ev("user_annotation", "bellows.sample", 100, 50),
        ev("user_annotation", "bellows.schedule", 200, 10),
        ev("user_annotation", "other.range", 0, 1000),         # not ours: ignored
        ev("cuda_runtime", "cudaLaunchKernel", 10, 2, corr=1),
        ev("cuda_runtime", "cudaLaunchKernel", 20, 2, corr=2),
        ev("cuda_runtime", "cudaLaunchKernel", 110, 2, corr=3),
        ev("cuda_runtime", "cudaLaunchKernel", 500, 2, corr=4),  # outside every bellows range
        ev("cuda_runtime", "cudaLaunchKernel", 30, 2, tid=9, corr=5),  # another thread
        ev("kernel", "gemm", 15, 40, tid=7, corr=1),
        ev("kernel", "gemm", 40, 40, tid=7, corr=2),   # overlaps the first: union 65
        ev("gpu_memcpy", "DtoH", 115, 5, tid=7, corr=3),
        ev("kernel", "x", 600, 7, tid=7, corr=4),
        ev("kernel", "y", 700, 3, tid=7, corr=5),
        ev("kernel", "z", 800, 1, tid=7, corr=99),     # no launch record
    ]
    b = b6.breakdown(events)
    assert b["device_ms"] == {"bellows.forward.mixed": 0.065, "bellows.sample": 0.005,
                              "unattributed": 0.011}
    assert b["device_union_ms"] == pytest.approx(0.081)
    assert b["host_ms"] == {"bellows.forward.mixed": 0.1, "bellows.sample": 0.05,
                            "bellows.schedule": 0.01}
    row = b6.sample_row(b, 5.0)["metrics"]
    assert row["device_bellows.forward.decode_ms"] == 0.0
    assert row["device_unattributed_fraction"] == pytest.approx(0.011 / 0.081)
    assert len(row) == 2 + 2 * 6 + 5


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
    assert window["ms"] > 0 and window["steps"] >= 3
    assert window["first_step"] + window["steps"] < engine.stats["steps"]  # a window, not all
    counts = b["host_range_counts"]
    assert counts["bellows.schedule"] == counts["bellows.sample"] == window["steps"]
    assert sum(v for k, v in counts.items() if k.startswith("bellows.forward.")) == \
        window["steps"]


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
