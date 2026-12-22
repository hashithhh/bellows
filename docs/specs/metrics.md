# Spec: `src/bellows/metrics.py` and `GET /metrics` (Phase 4, step 4.8)

Contract, not design. Drafted 2026-12-07 (Phase 4), from
`bench/DRAFT-metrics-spec.md`; owner check pending. Phase 4 started before the Phase 3 gate
closed, at Hashith's request.

## Interface

```python
CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"   # Prometheus text format
class Histogram:     observe(value); lines(name) -> list[str]
class EngineMetrics: set_gauges(queue_depth, batch_size, used_blocks, total_blocks)
                     observe_tokens(ttfts, gaps); render() -> str
BatchEngine.metrics: EngineMetrics      # the Phase 1 Engine has none: GET /metrics is 404 there
```

| Family | Type | Meaning |
|---|---|---|
| `bellows_queue_depth` | gauge | scheduler waiting list + requests in the inbox (not running, not control calls) |
| `bellows_scheduler_batch_size` | gauge | sequences in the current step; 0 once idle |
| `bellows_kv_cache_utilization_ratio` | gauge | allocated blocks / pool blocks |
| `bellows_engine_time_to_first_token_seconds` | histogram | engine submit to first token, engine clock |
| `bellows_engine_inter_token_latency_seconds` | histogram | gap between a request's tokens, preemption included |

Buckets as in the DRAFT spec. No labels other than `le`.

## Invariants and tests (`tests/contract/test_metrics.py`)

| # | Invariant |
|---|---|
| M1 | Buckets cumulative, `le` inclusive, increasing, `+Inf` equals `_count`; bad bounds refused |
| M2 | Every family has its `TYPE` line before its samples; output ends in a newline |
| M3 | A step's histogram observations are recorded before any of its events leave, so a client holding Done finds its tokens counted (TTFT count = requests, ITL count = requests × (tokens − 1)) |
| M4 | Gauges return to idle (0, 0, 0.0) after the last request; refreshed before each forward and after each step |
| M5 | `GET /metrics` serves `CONTENT_TYPE`; 404 for an engine without metrics |

## Known limits

Engine-clock numbers for operations, not ledger values: ledger TTFT and inter-token latency are
client-side and include HTTP and SSE (bench/load.py). Gauges are refreshed after a step's Done
events, so a scrape right after a Done can still show that step's batch. The prefix cache is not
in the batch engine, so utilization has no evictable-block term yet.
