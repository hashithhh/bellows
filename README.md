# Bellows

A small LLM inference server in Python and PyTorch: paged KV cache, continuous batching and
prefix caching, measured honestly. No custom kernels. It will be slower than vLLM; the claim is
"I built the mechanism and measured it", never "faster than".

Status: Phase 1 (baseline server) — not started. No performance number is valid until the
correctness gate B1 passes.

Licensed under Apache-2.0 (see `LICENSE`).
