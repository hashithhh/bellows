# DRAFT B3 · Resident sequences in an equal KV budget

Phase 2. Follow the [B2 shared environment and validity](DRAFT-B2.md). Hashith
signs before running. The model and weights are the same in both arms.

Reserve the same GPU KV tensor payload of 1,170 sixteen-token blocks per arm,
from a 2 GiB payload ceiling. Calculate 114,688 bytes per BF16 token as
`2 × 28 layers × 8 KV heads × 128 head_dim × 2 bytes`. Multiplying by 16 and
taking the floor of the ceiling in bytes gives 1,170 blocks. Keep model,
allocator, metadata and scratch overhead in the environment record and log
real reserved and allocated VRAM separately. Check at phase start that both
arms have room for the equal pool and identical non-pool memory requirements.
An unexpected CUDA OOM stops the attempt.

Count resident KV states immediately after prefill. Admit one request at a time
through the same engine entry point and keep it resident. No decode, eviction,
preemption or prefix reuse. Use max context 2,048. Prompt lengths cycle
512, 768, 1,024, 1,280 in that order. Prompt IDs are all `23811`. In the padded
arm each request reserves 2,048 slots, and any residual slots in the physical
budget stay unavailable to serve another request. In the paged arm allocate at
block size 16 and require actual writes. Synchronize CUDA after each prefill and before
reading residency. Stop an arm at the first capacity refusal without skipping
the refused request. Verify snapshots of block ownership and payload size for
all live requests. There is no arrival timer. Concurrency grows by one after
each successful admission.

Use one warm-up capacity scan per arm, then five paired measured scans,
resetting the whole pool between scans. Alternate which arm starts each pair,
starting with padded. Record every admission, refusal, and actual number of
tokens held. Report p50/p95 resident counts and per-pair paged/padded ratios.
The ratio of the slot arithmetic is a prediction. The p50 of measured ratios
is the ledger value. Target **≥2×**. Kill threshold **<1.2×**.
