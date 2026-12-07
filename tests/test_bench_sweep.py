"""4.1 sweep harness on CPU: the statistics, and real cohorts through both arms' servers."""

import time

import pytest
from support import require_module

from bench import sweep
from bench.load import Sample


def sample(i, send, tokens, done):
    return Sample(i, None, send, tuple(tokens), done)


def test_percentile_uses_ceil_rank():
    values = list(range(1, 21))  # 1..20
    assert sweep.percentile(values, 0.50) == 10
    assert sweep.percentile(values, 0.95) == 19
    assert sweep.percentile([7], 0.95) == 7
    with pytest.raises(ValueError):
        sweep.percentile([], 0.5)


def test_summarize_cohort_times_from_first_send_to_last_eof():
    # Two requests, 3 tokens each; times in ns.
    samples = [sample(0, 0, [10_000_000, 20_000_000, 30_000_000], 31_000_000),
               sample(1, 5_000_000, [25_000_000, 35_000_000, 45_000_000], 50_000_000)]
    r = sweep.summarize_cohort(samples, 3)
    assert r["elapsed_s"] == pytest.approx(0.05)
    assert r["throughput_tok_s"] == pytest.approx(6 / 0.05)
    assert sorted(r["ttft_ms"]) == [10.0, 20.0]
    assert r["itl_ms"] == [10.0, 10.0, 10.0, 10.0]
    assert r["ttft_p50_ms"] == 10.0 and r["ttft_p95_ms"] == 20.0


def test_summarize_cohort_refuses_short_streams():
    with pytest.raises(ValueError):
        sweep.summarize_cohort([sample(0, 0, [1, 2], 3)], 3)
    with pytest.raises(ValueError):
        sweep.summarize_cohort([], 3)


def test_arm_order_alternates_and_rows_are_flat():
    assert sweep.arm_order(0, ("a", "b")) == ("a", "b")
    assert sweep.arm_order(1, ("a", "b")) == ("b", "a")
    results = {"continuous": {16: {"throughput_tok_s": 1.0, "ttft_p50_ms": 2.0,
                                   "ttft_p95_ms": 3.0, "itl_p50_ms": 4.0, "itl_p95_ms": 5.0}}}
    row = sweep.sample_row(0, True, results)
    assert row["warmup"] is True
    assert row["metrics"] == {"continuous_c16_throughput_tok_s": 1.0,
                              "continuous_c16_ttft_p50_ms": 2.0, "continuous_c16_ttft_p95_ms": 3.0,
                              "continuous_c16_itl_p50_ms": 4.0, "continuous_c16_itl_p95_ms": 5.0}


def test_main_refuses_levels_that_do_not_divide_the_cohort():
    with pytest.raises(SystemExit):
        sweep.main(["--model-dir", "x", "--levels", "3"])


@pytest.mark.parametrize("arm", sweep.ARMS)
def test_run_arm_serves_every_level(arm, tiny_checkpoint, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("uvicorn")
    pytest.importorskip("httpx")
    qwen3 = require_module("bellows.model.qwen3")
    from bellows.kv.allocator import KVPool
    from fakes import IdCodec

    codec = IdCodec()
    monkeypatch.setattr(sweep, "PROMPT", codec.decode([5] * 8))
    monkeypatch.setattr(sweep, "PROMPT_IDS", (5,) * 8)
    monkeypatch.setattr(sweep, "OUTPUT_TOKENS", 3)
    monkeypatch.setattr(sweep, "REQUESTS", 8)
    monkeypatch.setattr(sweep, "MAX_CONTEXT", 32)
    monkeypatch.setattr(sweep, "MAX_BATCH", 4)
    model = qwen3.load(tiny_checkpoint, dtype=torch.float32)

    def make_pool():
        return KVPool(model.config, 32, block_size=4, dtype=model.dtype, device="cpu")

    warmups = {}
    results = sweep.run_arm(arm, model, codec, set(), (1, 2, 4), make_pool, warmups=warmups)
    assert set(results) == {1, 2, 4}
    for r in results.values():
        assert r["requests"] == 8 and len(r["ttft_ms"]) == 8 and len(r["itl_ms"]) == 16
        assert r["throughput_tok_s"] > 0
        assert "reference_ids" not in r          # B2 sends nothing beyond its cohorts
        assert [len(x["token_ns"]) for x in r["records"]] == [3] * 8
        assert not any(x["warmup"] for x in r["records"])
    assert all(x["warmup"] for x in warmups[arm]["records"]) and len(warmups[arm]["records"]) == 8
    if arm != "sequential":
        assert results[4]["engine_stats"]["preemptions"] == 0
        assert 1 <= results[4]["engine_stats"]["max_batch_seen"] <= 4


def test_run_arm_reference_stream_only_when_asked(tiny_checkpoint, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("uvicorn")
    pytest.importorskip("httpx")
    qwen3 = require_module("bellows.model.qwen3")
    from bellows.kv.allocator import KVPool
    from fakes import IdCodec

    codec = IdCodec()
    monkeypatch.setattr(sweep, "PROMPT", codec.decode([5] * 8))
    monkeypatch.setattr(sweep, "PROMPT_IDS", (5,) * 8)
    monkeypatch.setattr(sweep, "OUTPUT_TOKENS", 3)
    monkeypatch.setattr(sweep, "REQUESTS", 4)
    monkeypatch.setattr(sweep, "MAX_CONTEXT", 32)
    monkeypatch.setattr(sweep, "MAX_BATCH", 4)
    model = qwen3.load(tiny_checkpoint, dtype=torch.float32)

    def make_pool():
        return KVPool(model.config, 32, block_size=4, dtype=model.dtype, device="cpu")

    results = sweep.run_arm("continuous", model, codec, set(), (2,), make_pool, reference=True,
                            token_budget=64)
    assert len(results[2]["reference_ids"]) == 3


def test_run_arm_keeps_completed_cohorts_when_a_later_one_fails(tiny_checkpoint, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("uvicorn")
    pytest.importorskip("httpx")
    qwen3 = require_module("bellows.model.qwen3")
    from bellows.kv.allocator import KVPool
    from fakes import IdCodec

    codec = IdCodec()
    monkeypatch.setattr(sweep, "PROMPT", codec.decode([5] * 8))
    monkeypatch.setattr(sweep, "PROMPT_IDS", (5,) * 8)
    monkeypatch.setattr(sweep, "OUTPUT_TOKENS", 3)
    monkeypatch.setattr(sweep, "REQUESTS", 4)
    monkeypatch.setattr(sweep, "MAX_CONTEXT", 32)
    monkeypatch.setattr(sweep, "MAX_BATCH", 4)
    real, calls = sweep.cohort, []

    def flaky(url, c, **kw):
        calls.append(c)
        if len(calls) == 3:                 # warm-up, level 1, then level 2 fails
            raise RuntimeError("level 2 failed")
        return real(url, c, **kw)

    monkeypatch.setattr(sweep, "cohort", flaky)
    model = qwen3.load(tiny_checkpoint, dtype=torch.float32)

    def make_pool():
        return KVPool(model.config, 32, block_size=4, dtype=model.dtype, device="cpu")

    warmups, results = {}, {}
    with pytest.raises(RuntimeError, match="level 2"):
        sweep.run_arm("continuous", model, codec, set(), (1, 2), make_pool, warmups=warmups,
                      results=results)
    assert list(results) == [1] and "continuous" in warmups
    assert all(r["outcome"] == "length" for r in results[1]["records"])


def test_an_arms_pool_is_freed_once_collected(tiny_checkpoint, monkeypatch):
    """b2-20261207-b3b6d09 ran out of GPU memory: each arm's pool lived on in reference cycles.
    After run_arm and release() nothing may hold the pool."""
    import weakref

    torch = pytest.importorskip("torch")
    pytest.importorskip("uvicorn")
    pytest.importorskip("httpx")
    qwen3 = require_module("bellows.model.qwen3")
    from bellows.kv.allocator import KVPool
    from fakes import IdCodec

    codec = IdCodec()
    monkeypatch.setattr(sweep, "PROMPT", codec.decode([5] * 8))
    monkeypatch.setattr(sweep, "PROMPT_IDS", (5,) * 8)
    monkeypatch.setattr(sweep, "OUTPUT_TOKENS", 3)
    monkeypatch.setattr(sweep, "REQUESTS", 4)
    monkeypatch.setattr(sweep, "MAX_CONTEXT", 32)
    monkeypatch.setattr(sweep, "MAX_BATCH", 4)
    model = qwen3.load(tiny_checkpoint, dtype=torch.float32)
    refs = []

    def make_pool():
        pool = KVPool(model.config, 32, block_size=4, dtype=model.dtype, device="cpu")
        refs.append(weakref.ref(pool.k))
        return pool

    for arm in ("continuous", "sequential"):
        sweep.run_arm(arm, model, codec, set(), (2,), make_pool)
        assert sweep.release() == 0              # CPU: nothing on a GPU
        assert refs[-1]() is None, f"{arm} pool still referenced"


def test_build_engine_passes_the_token_budget(tiny_checkpoint):
    torch = pytest.importorskip("torch")
    qwen3 = require_module("bellows.model.qwen3")
    from bellows.kv.allocator import KVPool

    model = qwen3.load(tiny_checkpoint, dtype=torch.float32)
    pool = KVPool(model.config, 8, block_size=4, dtype=model.dtype, device="cpu")
    assert sweep.build_engine("continuous", model, pool, set(), 4096).scheduler.token_budget == 4096
    assert sweep.build_engine("static", model, pool, set()).scheduler.token_budget == \
        sweep.MAX_CONTEXT


def test_sample_row_pairs_throughput_ratios_within_a_trial():
    def r(tput):
        return {"throughput_tok_s": tput, "ttft_p50_ms": 1.0, "ttft_p95_ms": 1.0,
                "itl_p50_ms": None, "itl_p95_ms": None}
    row = sweep.sample_row(0, False, {"sequential": {16: r(50.0)}, "static": {16: r(200.0)},
                                      "continuous": {16: r(300.0), 32: r(310.0)}})
    m = row["metrics"]
    assert m["continuous_over_sequential_c16"] == 6.0
    assert m["continuous_over_static_c16"] == 1.5
    assert "continuous_over_sequential_c32" not in m and "continuous_c16_itl_p50_ms" not in m


def test_b4_campaign_runs_poisson_cohorts_in_rate_order(tiny_checkpoint, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("uvicorn")
    pytest.importorskip("httpx")
    qwen3 = require_module("bellows.model.qwen3")
    from bellows.kv.allocator import KVPool
    from bench import b4
    from bench.b9 import serve
    from fakes import IdCodec

    codec = IdCodec()
    monkeypatch.setattr(sweep, "PROMPT", codec.decode([5] * 8))
    monkeypatch.setattr(sweep, "PROMPT_IDS", (5,) * 8)
    monkeypatch.setattr(sweep, "OUTPUT_TOKENS", 3)
    monkeypatch.setattr(sweep, "MAX_CONTEXT", 32)
    monkeypatch.setattr(sweep, "MAX_BATCH", 4)
    model = qwen3.load(tiny_checkpoint, dtype=torch.float32)
    pool = KVPool(model.config, 32, block_size=4, dtype=model.dtype, device="cpu")
    engine = sweep.build_engine("continuous", model, pool, set())
    engine.start()
    url, server, thread, sock = serve(engine, codec)
    try:
        calls, steps = [], []
        engine.run_on_engine_thread(lambda: setattr(engine, "on_step", lambda e: steps.append(
            (time.perf_counter_ns(), e.queue_depth(), len(e.scheduler.running)))))
        warmups, rows = b4.campaign(url, rates=(200.0, 50.0), seeds=(1, 2), warmup_seed=0,
                                    count=6, on_cohort=lambda w, r: calls.append(1), steps=steps,
                                    sync=lambda: engine.run_on_engine_thread(lambda: None))
    finally:
        server.should_exit = True
        thread.join(30)
        sock.close()
        engine.stop()
    assert list(warmups) == [50.0, 200.0] and len(rows) == 2 and len(calls) == 6
    rec = rows[0][50.0]["records"][0]
    assert rec["scheduled_ns"] is not None and rec["send_ns"] >= rec["scheduled_ns"]
    for row in rows:
        for r in row.values():
            # Every step of a cohort is in its record: 6 requests x 3 tokens need >= 3 steps,
            # and the last step's sample (hook after its Done) is not lost.
            assert len(r["queue_depth_steps"]) >= 3 and r["queue_depth_steps"][-1][2] == 0
    for row in rows:
        assert list(row) == [50.0, 200.0]
        for r in row.values():
            assert r["requests"] == 6 and len(r["lateness_ms"]) == 6
            assert 1 <= r["max_outstanding"] <= 6
    # Same seed, same schedule: the planned gaps do not depend on the server.
    assert rows[0][50.0]["seed"] == 1
    row = b4.sample_row(rows[0])["metrics"]
    assert set(row) == {f"r{r}_{m}" for r in ("50", "200")
                        for m in ("ttft_p50_ms", "ttft_p95_ms", "lateness_p50_ms",
                                  "lateness_p95_ms")}
    pooled = b4.pooled(rows)
    assert pooled["50"]["n"] == 12 and pooled["200"]["ttft_p95_ms"] >= pooled["200"]["ttft_p50_ms"]
