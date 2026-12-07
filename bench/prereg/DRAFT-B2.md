# DRAFT B2 · Throughput at concurrency 16

> **Decided 2026-12-07 (Hashith, as recommended):** KV pool 320 blocks × 16 tokens for every batched arm (16 running × 10 blocks = 160, so no preemption; B2 measures scheduling, B5 covers preemption). This draft is still unsigned as a whole; registration needs his sign-off.

Phase 4. Hashith signs the final method and commands before any run. Thresholds
come from the Master Progress ledger.

## Shared environment for B2–B9

Use Qwen/Qwen3-0.6B, Apache-2.0, revision
`c1899de289a04d12100db370d81485cdf75e47ca`, with the pinned files and hashes
in [X2](X2.md). BF16 weights and activations, greedy decoding, no offload or
quantization. Use the RTX 4050 Laptop on Linux, AC online, `nvidia-powerd`
inactive and 60 W enforced. Complete the applicable B1 tiers on the measured
path and configuration first. For Phase 2, use B1 at batch 1 on the paged path.
For Phase 4 serving comparisons, use B1 at the relevant batch sizes, plus
token-level parity checks on the comparison workload. Each prompt below is
synthetic. Record tested prompt IDs and the fixed output count.

Before signing, pin the exact server and client commands, lockfiles, model
hashes, environment settings, and per-arm settings that the draft names. Run
through `scripts/with_gpu_lock.sh` and `scripts/measurement.py`. Have no
unrelated GPU compute processes, confirm the before and after environment, and
require uninterrupted valid 500 ms power sampling across the workload. Keep
the complete environment, raw records, summary, commands, and registration
and source SHAs. An invalid environment, failed request, partial cohort, or
missed kill threshold stops the registered campaign and preserves its records.
This draft allows no replacement attempts. For every distribution, sort the
samples and take the one-based ranks `ceil(p * N)` for p50 and p95.

## Workload and metric

Run three arms. Sequential executes one request at a time. Static batches
form from up to 16 waiting requests when the device becomes free and admit no
new arrivals while the batch runs. Continuous batching may admit between
steps. The 16-client closed-loop policy, route, prompt, output budget and
hardware apply to every arm, including the sequential arm. Use the same
model code and serving route. Disable reusable prefixes and speculative
decoding. Use a maximum context of 2,048 and cap each batched arm at 16. Every arm
uses a pool of 320 KV blocks of 16 tokens.

Each cohort sends 64 requests using `" hello" * 128` (128 input IDs, all
`23811`) and takes exactly 32 output tokens with EOS ignored. Each request
must produce 32 complete token events, valid prompt IDs and a `length` final
event, with EOF in 120 seconds. Use loopback HTTP and persistent connections
within a cohort. Run five trials. In each trial launch each arm once, send one
full warm-up cohort followed by one measured cohort, and shut the server down.
Use sequential/static/continuous on odd trials and continuous/static/sequential
on even trials. Keep the lock until the final shutdown and idle check pass.

Time cohorts with the client's `perf_counter_ns()`, from first request send
to last valid stream EOF. Divide 2,048 emitted tokens by that elapsed time
in seconds. Record all request timestamps and token counts including warm-up.
Report p50/p95 throughput per arm and for paired continuous/sequential and
continuous/static ratios. The first ratio's p50 is the ledger value. Target
**≥3×**. Kill threshold **<1.5×** against the sequential baseline.
