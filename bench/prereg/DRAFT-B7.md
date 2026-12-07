# DRAFT B7 · Repeat B2 and B3 on the open model

> **Decided 2026-12-07 (Hashith, as recommended):** B7 is a fresh, independent replication of B2 and B3 on Qwen3-0.6B (new run ids, same thresholds); the Crucible comparison moves to Phase 5 with its adapter (ADR-016). This draft is still unsigned as a whole; registration needs his sign-off.

Phase 4. The ledger's ≥0.5B constraint is satisfied by Qwen3-0.6B. The ledger
still refers to a Crucible comparison. ADR-016 places its adapter in Phase 5.
Confirm at sign-off that B7 records an independent replication on Qwen before
the Crucible adapter exists.

Run the exact workloads, settings, warm-ups, five paired repetitions, clocks,
and validity rules in [B2](DRAFT-B2.md) and [B3](B3.md). Register the
same Qwen revision and BF16 dtype. Pin the Phase 4 source commit, and run
with fresh server processes and separate run IDs and raw records. If a Phase
4 runtime cannot exercise the exact padded and paged capacity paths, stop
before taking data. Require the phase-appropriate B1 evidence on both paths.

Report p50/p95 paired ratios and the underlying counts and throughput, naming
the B2 and B3 run IDs and source SHAs alongside the independent replication.
The B7 ledger requires evidence of a paging gain on the larger model. Apply
B2's **<1.5×** and B3's **<1.2×** kill thresholds to their respective replicated
ratios. Use the original B2/B3 targets, with no extra B7 numeric threshold.
