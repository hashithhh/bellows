# Bellows: full details

The short version is in the [README](../README.md).

A small LLM inference server in Python and PyTorch: paged KV cache, continuous batching and
prefix caching, with no custom kernels. It will be slower than vLLM; the claim is
"I built the mechanism and measured it", never "faster than".

## Correctness first

No performance number counts until batched output matches single-request greedy decoding (B1).
At the commit every Phase 4 number below was measured on (`8f6ff55`), the strict fp32 gate
passes with requests joining mid-flight (G1, 320 KV blocks) and under memory pressure with
preemption (G2, 64 blocks), and the mutation check kills 28 of 28 seeded scheduler bugs.

## Measured results (Phase 4)

Commit hashes in this section and in `results/` predate a 2026-12-10 rewrite of this repository's
history (same trees, new hashes); `docs/commit-map.md` maps each one to its current commit.

Bellows process: RTX 4050 Laptop GPU (6 GB) capped at 60 W with Dynamic Boost off, driver
595.99.02, CUDA 13.2, PyTorch 2.15.0+cu132, Qwen3-0.6B (revision `c1899de`) in bf16, engine
commit `8f6ff55`. Each measurement is pre-registered in `bench/prereg/` (the curve's one
deviation is noted under it), and its data is in `results/` (B6's profiler traces are kept off
git; see `results/b6-20261208-8f6ff55/TRACES.md`). Unless a row says otherwise, the workload is
a 128-token prompt and 32 output tokens with 16 closed-loop clients.

Throughput by number of clients (`results/curve41-n2-20261208-8f6ff55`, p50 of 2 trials per
point; the registration says 1 trial, but the measurement harness requires at least 2):

| Clients | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Sequential, tok/s | 35.8 | 36.4 | 36.5 | 36.5 | 36.4 | 36.7 |
| Continuous batching, tok/s | 36.3 | 53.4 | 75.2 | 95.1 | 110.4 | 110.6 |
| Continuous, TTFT (p50 over 2 trials of each trial's request p50), ms | 42 | 59 | 80 | 132 | 255 | 4,763 |

At 32 clients throughput stays flat: at most 16 sequences run at once, and the rest wait.

| Measurement | Result (p50 / p95) |
|---|---|
| B2: throughput at 16 clients, continuous batching ÷ one request at a time (5 paired trials) | 3.01× / 3.03×; continuous ÷ static batching 1.14× / 1.14× |
| B3 (commit `f7b54fc`), repeated as B7 (commit `8f6ff55`): sequences that fit in the same KV memory, paged ÷ padded (prompts cycling 512 / 768 / 1,024 / 1,280 tokens, 128 output tokens, admitted one at a time and kept resident, 5 rounds) | 2.00× / 2.00× both times (18 vs 9) |
| B4: TTFT under open-loop arrivals at 2 / 4 / 8 requests/s (all 320 requests of 5 cohorts pooled per rate) | 82 / 161 ms; 267 / 4,034 ms; 3,371 / 7,892 ms |
| B6: 32-step PyTorch profiler windows starting when 16 requests are running (5 windows; each figure is that metric's own p50 over the windows) | wall time 8.48 s; GPU active 1.11 s; decode 98.6% of GPU-active time; the scheduler's own time 6.0 ms |
| B8: Bellows ÷ vLLM 0.34.0 at the same percentile (5 paired trials; latencies pool all requests, throughput is one value per cohort) | TTFT 2.53× / 2.06×; inter-token latency 10.1× / 9.7×; throughput 0.117× / 0.116× |
| B9 (Phase 2, commit `c05c7b1`): TTFT with prefix caching off vs on, one request at a time, 640-token prompts sharing a 512-token prefix, 20 pairs | 55.2 vs 42.3 ms p50 |

vLLM is a measured baseline here, not a target. For B8 vLLM ran in its own environment
(PyTorch 2.14.0+cu130, CUDA 13.0) in eager mode with prefix caching off, and the same limits of
16 sequences and 4,096 tokens per step. B6 profiles Bellows only: in the profiled windows Bellows' decode
steps leave the GPU idle most of the time, which is consistent with the B8 gap but does not measure
vLLM. The point of this project is the scheduler and the memory manager, measured honestly.

## Run it

```sh
BELLOWS_MODEL=~/models/qwen3-0.6b docker compose up        # needs the NVIDIA container runtime
curl -N localhost:8000/generate -d '{"prompt": "Hello", "max_new_tokens": 32}' \
     -H 'content-type: application/json'
```

Or without Docker: `uv sync --extra cu132 --group test`, then
`PYTHONPATH=src uv run python -m bellows.serve --model-dir <dir>`. `<dir>` is a Hugging Face
Qwen3 directory (served in bf16), or a Crucible model converted with
`python -m scripts.convert_crucible <checkpoint.pt> <tokenizer.model> <out dir>` (served in fp32).
`GET /metrics` gives queue depth, batch size and KV-cache use in Prometheus format.

`POST /v1/completions` takes the part of OpenAI's request format that a greedy server can honour:
`prompt`, `max_tokens`, `stream`, and `temperature` only as 0. Leaving `temperature` out also gives
greedy output. Anything else is refused with 422. There is no chat endpoint.

### Try it without a GPU

This serves [Crucible](https://github.com/hashithhh/crucible), a 26M-parameter story model, on a CPU.

```sh
uv sync --extra cpu --group test
curl -LO https://github.com/hashithhh/crucible/releases/download/v1.0/crucible-s25.pt
curl -LO https://github.com/hashithhh/crucible/raw/main/models/tinystories-2048.model
PYTHONPATH=src uv run --no-sync python -m scripts.convert_crucible crucible-s25.pt tinystories-2048.model crucible-served
PYTHONPATH=src uv run --no-sync python -m bellows.serve --model-dir crucible-served --device cpu
```

Then, in another terminal:

```sh
curl localhost:8000/v1/completions -H 'content-type: application/json' \
     -d '{"prompt": "Once upon a time, a little fox", "max_tokens": 60}'
```

### When a client leaves

A request whose client disconnects is cancelled between two steps, whether it is running or waiting.
One check on 2026-12-22, on a laptop CPU with Crucible: six streams of 400 tokens were closed after
the first token of each. Memory was free again after 0.03 s. The version before this change kept
writing for 15.9 s. This is a single run that shows the behaviour, not a registered benchmark. The
GPU results above were measured before this change and have not been repeated.

## Phase 5: serving Crucible

Crucible is a 26M-parameter model trained from scratch in a separate project.
Bellows serves it through the same engine (`src/bellows/model/crucible.py`, which reuses the Qwen3
forward's attention, paging and batching). Its correctness gate and benchmark are registered in
`bench/prereg/B10.md` (with two dated amendments: the G2 pool raised from 64 to 96 blocks, and
the full Crucible commit recorded as the model revision).

**B10 correctness (PASS).** 32 fixed TinyStories prompts (18–177 tokens), up to 128 new tokens,
greedy, strict fp32 with the `math` attention backend. The engine over HTTP (E), the cache-free
reference (R) and Crucible's own training code (O) agree on every token: 4,096 compared steps for
each pair, 0 divergences, in both runs. G1 (staggered arrivals, 320-block pool, max batch 16,
63 mid-flight joins, 0 preemptions) at `6eb2b37`; G2 (all at once, 96-block pool, max batch 16,
42 preemptions) at `70fde4b`. 18 of the 32 prompts reach EOS under R. Mutant score 32/32.
Data: `results/b10-g1-20261215-6eb2b37`, `results/b10-g2-20261215-70fde4b`.

**B10 throughput (no threshold).** The B2 workload on Crucible: 16 concurrent clients, the
128-token prompt, 32 new tokens, fp32, 1 warm-up and 5 counted trials at `70fde4b`. p50 (p95)
over trials:

| Arm | Throughput tok/s | TTFT p50 ms | ITL p50 ms |
|---|---|---|---|
| sequential | 136.8 (138.9) | 3505 (3571) | 7.1 (7.2) |
| static batching | 208.6 (213.5) | 1829 (1889) | 18.3 (18.9) |
| continuous batching | 259.6 (266.0) | 112 (118) | 58.6 (62.7) |

Continuous over sequential: 1.92× (p95 1.94×); continuous over static: 1.25× (1.29×). This is a
26M model in fp32, so it is a scheduling result, not a model-speed one; it is not compared with
vLLM. Environment: RTX 4050 Laptop at a 60 W cap (nvidia-powerd stopped), driver 595.112.07,
CUDA 13.2, PyTorch 2.15.0+cu132. Data: `results/b10-perf-20261215-70fde4b`.

Licensed under Apache-2.0 (see `LICENSE`).
