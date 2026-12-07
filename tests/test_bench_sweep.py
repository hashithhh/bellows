"""4.1 sweep harness on CPU: the statistics, and real cohorts through both arms' servers."""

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

    results = sweep.run_arm(arm, model, codec, set(), (1, 2, 4), make_pool)
    assert set(results) == {1, 2, 4}
    for r in results.values():
        assert r["requests"] == 8 and len(r["ttft_ms"]) == 8 and len(r["itl_ms"]) == 16
        assert r["throughput_tok_s"] > 0
    if arm != "sequential":
        assert results[4]["engine_stats"]["preemptions"] == 0
        assert 1 <= results[4]["engine_stats"]["max_batch_seen"] <= 4
