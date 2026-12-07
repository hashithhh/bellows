# DRAFT B4 · TTFT under sustained offered load

> **Decided 2026-12-07 (Hashith, as recommended):** the 120 s stream limit counts from the actual send, the same boundary as TTFT; send lateness against the schedule is recorded separately. This draft is still unsigned as a whole; registration needs his sign-off.

Phase 4. Follow the [B2 shared environment and validity](DRAFT-B2.md). Freeze
this workload and request handling before running.

Use the continuous-batching arm and fixed 128-input/32-output token workload
from B2 with `ignore_eos=true`, maximum admitted batch 16 and reusable prefix
caching off. For each of 2, 4 and 8 arrivals/s, send 64 requests on a clocked
Poisson schedule with the first request at zero. Use seeds 100–104 for the
five measured cohorts and seed 99 for one warm-up cohort per rate. Compute
absolute deadlines from the cumulative exponential gaps using
`random.Random(seed).expovariate(rate)`. Start the cohorts in ascending rate
order with a full drain at the end of each. Allow up to 64 outstanding clients
and no artificial client-side cap below that. Record scheduled time, actual
send time, queue depth if available, and observed outstanding concurrency.

Use loopback HTTP and `perf_counter_ns()` to timestamp sends and complete SSE
token frames. TTFT includes time after the actual client send, including
server queue time. Also retain schedule-to-send lateness so the offered load
is checkable. Coalesced token frames share one receive timestamp. Require 64
successful streams per cohort with 32 valid tokens and `length` termination.
The stream must close within 120 seconds of its actual send. Record any
unfinished or failed requests and stop the campaign if one occurs.

Report p50/p95 TTFT over all 320 valid measured observations per rate, and
retain raw cohort membership and p50/p95 send lateness. The ledger records
p50 and p95. It sets no speed threshold for B4.
