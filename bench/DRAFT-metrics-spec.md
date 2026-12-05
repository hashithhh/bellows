# DRAFT Phase 4 profiling and metrics

## Toy trace capture

Install the locked CPU test environment. The fixture verifies Chrome trace
export, one host annotation for prefill, three for scheduling and three for
decode, and an actual PyTorch CPU operator. View the emitted JSON in a Chrome
trace viewer. The toy timings have no bearing on a ledger result.

```sh
uv sync --locked --python 3.12.16 --extra cpu --group test
trace_dir=$(mktemp -d)
CUDA_VISIBLE_DEVICES='' uv run --no-sync python scripts/DRAFT-profile-toy.py "$trace_dir/toy.json"
```

For Phase 4, pin profiler options and range names for B6 before collecting
data. After the registered warm-up, enable CPU and CUDA activities and
synchronize the device at capture boundaries. Add host ranges around enqueue,
prefill, decode and scheduling in the owner’s engine. Associate device
intervals with the host launch ranges via profiler correlation IDs. Tag device
work shared by prefill and decode as mixed. Calculate interval unions and keep
CPU scheduler self-time on the host timeline. Check for both expected host
ranges and CUDA activity before accepting a result. Keep the registered
traces in `profiles/` with the result and environment record.

## Proposed Prometheus families

Expose a consistent snapshot of the engine-owned gauges at `GET /metrics`.
Emit classic histograms, with `le` as the only histogram bucket label and no
application labels on any family. Scrape target labels are configured by
Prometheus. Durations use seconds. Histogram bounds are inclusive and every
histogram includes `+Inf`.

| Metric | Type | Observation | Bucket upper bounds in seconds |
|---|---|---|---|
| `bellows_queue_depth` | Gauge | Requests waiting for admission or resume, excluding executing requests | — |
| `bellows_scheduler_batch_size` | Gauge | Distinct requests participating in the current step, zero when idle | — |
| `bellows_kv_cache_utilization_ratio` | Gauge | Distinct occupied blocks divided by total blocks, including evictable cached blocks until they return to the free pool | — |
| `bellows_engine_time_to_first_token_seconds` | Histogram | Engine enqueue to first token emission for each request that emits a token | 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60 |
| `bellows_engine_inter_token_latency_seconds` | Histogram | Time between each adjacent pair of emitted tokens in the same request, including any intervening preemption | 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5 |

Use the engine’s monotonic clock for both histograms. On termination, discard
the per-request timing state. Client TTFT and ITL for the ledger use the
loopback measurement clock and raw samples under the signed row method.
Count a shared KV block once even when several requests reference it. Publish
utilization only after a nonempty pool has initialized.

The implementation and route remain future Phase 4 work. Check the snapshot
and histogram output with an admitted request, a requeued request, shared
blocks and coalesced emissions once the owner modules exist. [Prometheus naming guidelines](https://prometheus.io/docs/practices/naming/) · [Prometheus metric types](https://prometheus.io/docs/concepts/metric_types/)
