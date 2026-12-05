# DRAFT B6 · Where prefill, decode and scheduling spend time

Phase 4. Follow the [B2 shared environment and validity](DRAFT-B2.md). Use
B2's continuous arm at closed-loop concurrency 16. Keep the same prompt and
output lengths, server settings and limits. Each cohort sends 64 requests.
Use one unprofiled full warm-up and five measured profile cohorts. Use the
same workload and a completed drain between cohorts. Configure the PyTorch
profiler at sign-off to capture CPU and CUDA activities for the full cohort,
with stack capture, shape recording and memory profiling off. Export each
trace. If the required activity or correlation is absent, stop the campaign.

Before signing, bind named host ranges for prefill submissions, decode
submissions and scheduling. For mixed steps, retain the request roles and
label GPU operations shared by both as mixed. Assign GPU kernel intervals
through their recorded launch correlation. Calculate the union of intervals
within each category and across all kernels, retaining overlap and unattributed
intervals. Compute host scheduler self time from the marked CPU ranges,
excluding nested work. Report scheduler CPU time and device activity on
their own timelines. Avoid adding overlapping categories to infer wall time.

Synchronize CUDA at cohort boundaries. Measure overall per-cohort elapsed
time with host `perf_counter_ns()` and use the profiler's GPU activity clock
for kernel durations. Keep the raw trace, range mapping and per-cohort
components. Report p50/p95 time for each component and the overall time
across five cohorts. Also report p50/p95 fractions against the GPU activity
union where the denominator is nonzero. The ledger records the breakdown
and specifies no numeric kill threshold.
