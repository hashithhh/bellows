# DRAFT B9 · TTFT from a shared prefix

Phase 2. Follow the [B2 shared environment and validity](DRAFT-B2.md), with
Phase 2 B1 evidence for the cache-off and cache-on paths. Use one outstanding
request, a 2,048-token context and a pool of 256 sixteen-token blocks in both
arms. No concurrent clients, evictions or other reusable entries. Clear the
cache before each primer, retaining it for the measured request on the
cache-on path.

Each pair starts with a primer of `" hello" * 512 + " world" * 128` and one
output token. Then send `" hello" * 512 + " hello" * 128` and request 32
output tokens. Ignore EOS in both. On the pinned tokenizer, the 512-token
prefix is ID `23811` throughout. The 128-token tails repeat `1879` in the
primer and `23811` in the measured request. Recheck the exact IDs before
signing. Both arms run the primer
and send the measured request immediately after its stream EOF. Require 32
full shared blocks on the cache-on path and zero reuse on the disabled path.
Verify the outputs agree on both paths according to the signed B1 tiers.

Warm up with three complete primer/measurement pairs per arm. Record 20
measured pairs per arm, alternating arm order between pairs, starting with
reuse disabled. Re-initialize cache state while keeping model weights loaded.
Use loopback HTTP and a 120-second deadline for each stream. Record client
`perf_counter_ns()` at send and on the first complete token frame. Keep
every primer and request record, along with actual hit counters. Report
p50/p95 TTFT per arm and across paired disabled/enabled TTFT ratios. The
ledger records the difference with and without reuse and specifies no
numeric kill threshold.
