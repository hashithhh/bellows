"""Contract tests for src/bellows/metrics.py and GET /metrics (4.8, bench/DRAFT-metrics-spec.md)."""

import re
import time

import pytest
from support import require_module

metrics = require_module("bellows.metrics")


def parse(text):
    """{sample line name+labels: value}; checks TYPE precedes samples and the trailing newline."""
    assert text.endswith("\n")
    samples, typed = {}, set()
    for line in text.splitlines():
        if line.startswith("# TYPE "):
            typed.add(line.split()[2])
        elif line and not line.startswith("#"):
            key, value = line.rsplit(" ", 1)
            base = re.sub(r"(_bucket|_sum|_count)?(\{.*\})?$", "", key)
            assert base in typed, f"{key} before its TYPE line"
            assert key not in samples
            samples[key] = float(value)
    return samples


def test_histogram_buckets_are_cumulative_inclusive_and_end_at_inf():
    h = metrics.Histogram((0.1, 1, 5))
    for v in (0.1, 0.5, 1.0, 7.0):
        h.observe(v)
    lines = h.lines("x")
    assert lines == ['x_bucket{le="0.1"} 1', 'x_bucket{le="1"} 3', 'x_bucket{le="5"} 3',
                     'x_bucket{le="+Inf"} 4', "x_sum 8.6", "x_count 4"]
    with pytest.raises(ValueError):
        metrics.Histogram((1, 0.5))


def test_render_is_valid_exposition_with_every_family():
    m = metrics.EngineMetrics()
    m.set_gauges(queue_depth=3, batch_size=2, used_blocks=5, total_blocks=20)
    m.observe_tokens([0.02], [0.004, 0.03])
    s = parse(m.render())
    assert s["bellows_queue_depth"] == 3 and s["bellows_scheduler_batch_size"] == 2
    assert s["bellows_kv_cache_utilization_ratio"] == 0.25
    assert s['bellows_engine_time_to_first_token_seconds_bucket{le="0.025"}'] == 1
    assert s["bellows_engine_time_to_first_token_seconds_count"] == 1
    assert s['bellows_engine_inter_token_latency_seconds_bucket{le="0.005"}'] == 1
    assert s['bellows_engine_inter_token_latency_seconds_bucket{le="+Inf"}'] == 2


def test_metrics_endpoint_counts_every_token_of_a_batch_run(lively_checkpoint, lively_cases):
    torch = pytest.importorskip("torch")
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("uvicorn")
    qwen3 = require_module("bellows.model.qwen3")
    batch_mod = require_module("bellows.batch_engine")
    server_mod = require_module("bellows.server")
    from bellows.kv.allocator import KVPool
    from fakes import IdCodec
    from support import serving

    class Shim:  # serving() builds engine_mod.Engine; point it at the batch engine
        Engine = batch_mod.BatchEngine

    model = qwen3.load(lively_checkpoint, dtype=torch.float32)
    pool = KVPool(model.config, 64, block_size=16, dtype=torch.float32, device="cpu")
    codec = IdCodec()
    with serving(Shim, server_mod, model, codec, max_len=128, kv_pool=pool,
                 max_batch=4) as (base, eng):
        reqs = [eng.submit(p, 6, ignore_eos=True) for p, _ in lively_cases[:3]]
        for r in reqs:
            while not hasattr(r.events.get(timeout=60), "reason"):
                pass
        response = httpx.get(f"{base}/metrics")
        assert response.status_code == 200
        assert response.headers["content-type"] == metrics.CONTENT_TYPE
        # Histograms are recorded before any event of their step leaves: exact on first scrape.
        s = parse(response.text)
        assert s["bellows_engine_time_to_first_token_seconds_count"] == 3
        assert s["bellows_engine_inter_token_latency_seconds_count"] == 3 * 5
        # Gauges are refreshed after the step's Done events, so poll briefly for idle.
        deadline = time.monotonic() + 5
        while s["bellows_scheduler_batch_size"] != 0 and time.monotonic() < deadline:
            time.sleep(0.01)
            s = parse(httpx.get(f"{base}/metrics").text)
    assert s["bellows_queue_depth"] == 0 and s["bellows_scheduler_batch_size"] == 0
    assert s["bellows_kv_cache_utilization_ratio"] == 0.0


def test_metrics_endpoint_404_for_the_phase1_engine(tiny_checkpoint):
    torch = pytest.importorskip("torch")
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("uvicorn")
    qwen3 = require_module("bellows.model.qwen3")
    engine_mod = require_module("bellows.engine")
    server_mod = require_module("bellows.server")
    from fakes import IdCodec
    from support import serving

    model = qwen3.load(tiny_checkpoint, dtype=torch.float32)
    with serving(engine_mod, server_mod, model, IdCodec(), max_len=32) as (base, _):
        assert httpx.get(f"{base}/metrics").status_code == 404
