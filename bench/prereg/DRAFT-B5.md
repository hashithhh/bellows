# DRAFT B5 · Queue wait under preemption

Phase 3. Follow the [B2 shared environment and validity](DRAFT-B2.md).
Confirm scheduler instrumentation and the preemption workload at sign-off.
Use ADR-013 requeue ordering by original arrival and recomputation on resume.

Use a 4,096-token KV pool at 16 tokens per block, max context 2,048 and max
admitted batch 16. Turn prefix reuse off. Run 12 closed-loop clients, each
with four requests. Start clients together. Even-index clients send 256 input
IDs and request 256 output tokens. Odd-index clients send 512 input IDs and
request 64 output tokens. Input IDs are all `23811`. Ignore EOS. Each client
submits its next request after the previous stream closes. The fixed total
outstanding cap is 12. Use one warm-up cohort and five measured cohorts, with
an empty queue and KV pool at each start. Warm-up must exercise preemption in
the intended path. Each measured cohort must show at least one preemption and
resume. Zero preemptions leave the requested policy untested and stop the
campaign. Require every request to finish correctly within 180 seconds of send.

Use the engine's `perf_counter_ns()` to record the transition into and out of
each waiting interval, including requeues, and record the original enqueue
sequence to break timestamp ties. Retain every transition, progress counter,
preemption reason and completion. Record the longest individual queue interval
in every cohort and p50/p95 across the five maxima. Also keep each request's
sum of waiting intervals and p50/p95 across all measured intervals.

The ledger kill threshold is **unbounded wait**. A scheduler state or trace
that demonstrates indefinite postponement with eligible work fails B5. An
incomplete finite sampling window cannot establish an unbounded wait or pass
the gate. Investigate the recorded queue state before claiming a result.
