# Bellows

A small LLM inference server in Python and PyTorch: paged KV cache, continuous batching and
prefix caching, measured honestly. No custom kernels. It will be slower than vLLM; the claim is
"I built the mechanism and measured it", never "faster than".

## Correctness first

No performance number counts until batched output matches single-request greedy decoding (B1).
At the commit every Phase 4 number below was measured on (`8f6ff55`), the strict fp32 gate
passes with requests joining mid-flight (G1, 320 KV blocks) and under memory pressure with
preemption (G2, 64 blocks), and the mutation check kills 28 of 28 seeded scheduler bugs.

## Measured results (Phase 4)

RTX 4050 Laptop GPU (6 GB) capped at 60 W with Dynamic Boost off, driver 595.99.02, CUDA 13.2,
PyTorch 2.15.0+cu132, Qwen3-0.6B (revision `c1899de`) in bf16. 128-token prompts, 32 output tokens.
Each number is p50 / p95 over 5 trials; every run is pre-registered in `bench/prereg/`, and its raw
data is in `results/`.

Throughput by concurrency (`results/curve41-n2-20261208-8f6ff55`, 2 trials per point, p50):

| Concurrency | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Sequential, tok/s | 35.8 | 36.4 | 36.5 | 36.5 | 36.4 | 36.7 |
| Continuous batching, tok/s | 36.3 | 53.4 | 75.2 | 95.1 | 110.4 | 110.6 |
| Continuous TTFT p50, ms | 42 | 59 | 80 | 132 | 255 | 4,763 |

At 32 clients throughput stays flat because at most 16 sequences run at once, so the rest wait in the queue.

| Measurement | Result |
|---|---|
| B2: throughput at 16 clients, continuous batching vs one request at a time | 3.01× / 3.03× (continuous ÷ static batching: 1.14×) |
| B3/B7: sequences that fit in the same KV memory, paged vs padded | 2.00× (18 vs 9) |
| B4: TTFT under open-loop load at 2 / 4 / 8 requests/s | 82 / 161 ms, 267 / 4,034 ms, 3,371 / 7,892 ms |
| B6: where a decode step's time goes (PyTorch profiler, 32 steps at batch 16) | GPU busy 13% of the window; 98.6% of GPU time is decode; the scheduler takes 6 ms of 8.5 s. Decode is host-bound |
| B8: Bellows ÷ vLLM 0.34.0, same model, GPU and load | TTFT 2.53× / 2.06×, inter-token latency 10.1× / 9.7×, throughput 0.117× / 0.116× |
| B9: TTFT with vs without a 512-token shared prefix | 42 ms vs 55 ms p50 |

vLLM is a measured baseline here, not a target. Bellows is far slower per token, because it runs
eager PyTorch with per-request Python work in each step (B6). The point of this project is the
scheduler and the memory manager, measured honestly.

Licensed under Apache-2.0 (see `LICENSE`).
