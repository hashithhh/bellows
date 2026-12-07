"""Engine metrics in the Prometheus text format (4.8; bench/DRAFT-metrics-spec.md).

No client library: the format is a few lines of text (prometheus.io, "Exposition formats":
`# TYPE` before the samples, histogram buckets cumulative in increasing `le` order, a `+Inf`
bucket equal to `_count`, then `_sum` and `_count`). The engine thread writes; the server reads a
snapshot under one lock, so a scrape never sees a step half-recorded.

These are operational numbers on the engine's clock. Ledger TTFT and inter-token latency stay
client-side (bench/load.py), because they must include HTTP and SSE.
"""

from __future__ import annotations

import threading

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
TTFT_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60)
ITL_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5)


class Histogram:
    def __init__(self, bounds):
        if list(bounds) != sorted(set(bounds)):
            raise ValueError("bucket bounds must be strictly increasing")
        self.bounds = tuple(float(b) for b in bounds)
        self.counts = [0] * len(self.bounds)   # per bucket, not cumulative; render() sums
        self.count, self.sum = 0, 0.0

    def observe(self, value: float) -> None:
        self.count += 1
        self.sum += value
        for i, bound in enumerate(self.bounds):
            if value <= bound:                 # `le` is inclusive
                self.counts[i] += 1
                return                         # above every bound: only +Inf (= count) has it

    def lines(self, name: str) -> list[str]:
        out, running = [], 0
        for bound, n in zip(self.bounds, self.counts):
            running += n
            out.append(f'{name}_bucket{{le="{bound:g}"}} {running}')
        out.append(f'{name}_bucket{{le="+Inf"}} {self.count}')
        out.append(f"{name}_sum {self.sum!r}")
        out.append(f"{name}_count {self.count}")
        return out


class EngineMetrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.queue_depth = 0
        self.batch_size = 0
        self.kv_utilization = 0.0
        self.ttft = Histogram(TTFT_BUCKETS)
        self.itl = Histogram(ITL_BUCKETS)

    def set_gauges(self, *, queue_depth: int, batch_size: int, used_blocks: int,
                   total_blocks: int) -> None:
        with self._lock:
            self.queue_depth = queue_depth
            self.batch_size = batch_size
            self.kv_utilization = used_blocks / total_blocks if total_blocks else 0.0

    def observe_tokens(self, ttfts: list[float], gaps: list[float]) -> None:
        """One step's observations together, so a scrape sees all of a step or none of it."""
        with self._lock:
            for v in ttfts:
                self.ttft.observe(v)
            for v in gaps:
                self.itl.observe(v)

    def render(self) -> str:
        with self._lock:
            lines = [
                "# HELP bellows_queue_depth Requests waiting for admission or resume.",
                "# TYPE bellows_queue_depth gauge",
                f"bellows_queue_depth {self.queue_depth}",
                "# HELP bellows_scheduler_batch_size Sequences in the current step; 0 when idle.",
                "# TYPE bellows_scheduler_batch_size gauge",
                f"bellows_scheduler_batch_size {self.batch_size}",
                "# HELP bellows_kv_cache_utilization_ratio Allocated KV blocks over pool blocks.",
                "# TYPE bellows_kv_cache_utilization_ratio gauge",
                f"bellows_kv_cache_utilization_ratio {self.kv_utilization!r}",
                "# HELP bellows_engine_time_to_first_token_seconds Engine submit to first token.",
                "# TYPE bellows_engine_time_to_first_token_seconds histogram",
                *self.ttft.lines("bellows_engine_time_to_first_token_seconds"),
                "# HELP bellows_engine_inter_token_latency_seconds Gap between a request's tokens.",
                "# TYPE bellows_engine_inter_token_latency_seconds histogram",
                *self.itl.lines("bellows_engine_inter_token_latency_seconds"),
            ]
        return "\n".join(lines) + "\n"
