# X5 conclusions

The [registered method](prereg/X5.md) ran twice on the RTX 4050 Laptop GPU
with the enforced limit at 60 W, AC online and `nvidia-powerd` inactive.
The runner marked the attempt valid. Python 3.12.16, Torch 2.15.0+cu132,
Transformers 5.26.0 and the pinned BF16 Qwen3-0.6B checkpoint were used.
The environment, method SHA and workload SHA are in the
[summary](../results/x5-60w-20261205/summary.json).

## Sustained load and warm-up

| Sensor | N | p50 | p95 |
|---|---:|---:|---:|
| SM clock | 600 | 2,550 MHz | 2,580 MHz |
| GPU temperature | 600 | 66 °C | 66 °C |
| First stable window endpoint | 2 | 29.525 s | 29.526 s |

Use **30 seconds** as the candidate warm-up for this sustained FP16 matmul
load with the registered cooldown and power conditions. The rule has a
30-reading window, so the experiment does not resolve settlement faster
than the first such window. A serving workload needs its own preregistered
warm-up. Keep the lock, AC, inactive daemon and continuous 60 W coverage
as validity requirements. Reject incomplete thermal series and keep invalid
attempts with their raw records. [Thermal readings](../results/x5-60w-20261205/x5-thermal.jsonl)

## Clock choice

| FP16 square matmul | N paired | CUDA event p50 / p95 (ms) | Synchronized host p50 / p95 (ms) | Paired host minus event p50 / p95 (ms) |
|---|---:|---:|---:|---:|
| 1,024 | 40 | 0.119 / 0.128 | 0.130 / 0.147 | 0.011 / 0.013 |
| 4,096 | 40 | 5.378 / 5.430 | 5.402 / 5.476 | 0.022 / 0.042 |
| 8,192 | 40 | 42.811 / 43.724 | 42.883 / 43.764 | 0.037 / 0.062 |

Use CUDA events for device elapsed time and the host clock for elapsed
time including submission and synchronization. For the smallest kernel,
the paired host overhead is material even with an explicit sync. Keep the
boundary and clock explicit in any reported metric.
[Timing pairs](../results/x5-60w-20261205/x5-timing.jsonl)

## Free VRAM after BF16 load

| CUDA reading | N | p50 | p95 |
|---|---:|---:|---:|
| Free before model load | 2 | 5.917 GB | 5.917 GB |
| Free after model load | 2 | 4.701 GB | 4.701 GB |
| Decrease in free memory | 2 | 1.216 GB | 1.216 GB |
| Torch allocated after load | 2 | 1.192 GB | 1.192 GB |
| Theoretical KV upper bound | 2 | 40,986 tokens | 40,986 tokens |

GB is decimal. The allocation and free-memory delta are consistent with
Architecture's approximate 1.2 GB weight estimate. The KV upper bound uses
114,688 bytes per token and excludes serving activations, temporary buffers,
allocator headroom and cache metadata. The observations establish the free
memory after weights load. Capacity under serving load is a separate test.
[Memory snapshots](../results/x5-60w-20261205/x5-vram.jsonl)
