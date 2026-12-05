# DRAFT B8 · Matched vLLM baseline

Phase 4. Follow the [B2 shared environment and validity](DRAFT-B2.md). Require
a valid local vLLM fit assessment before registration. Use pinned vLLM 0.34.0
and Torch 2.14.0+cu130 from the separate [X2](X2.md) environment. Record the
actual Torch and CUDA versions of each engine process in its result.

Run B2's fixed 128-input/32-output cohort, 64 requests with 16 closed-loop
clients, using the Bellows continuous arm and one vLLM server in turn. Set
max context 2,048, max admitted sequences 16 and a 4,096-token budget for
each. Disable reusable prefixes, offload and quantization. Use vLLM eager
mode and `gpu_memory_utilization=0.90`. Log the actual KV allocations and
server launch flags. Use greedy streaming, no EOS stop, no templates, and
identical model hash, BF16 dtype, prompt token IDs, output length and power
checks. Verify the vLLM streaming route can provide complete per-token
boundaries and agreed token IDs before registration. If it aggregates multiple
tokens without boundary information, stop before comparing ITL.

Run five paired trials. Launch each engine once per trial, send one warm-up
and one measured cohort, then shut it down. Start with Bellows and alternate
which engine starts each pair. Keep the same loopback timing boundary and
120-second stream limit. Record each send, complete token frame and valid terminal
outcome with the client's `perf_counter_ns()`. Compare TTFT and inter-token
latency in ms, and output tokens/sec over each cohort's first send to last
stream EOF. Report p50 and p95 per engine with raw observations. Give the
ratio of Bellows divided by vLLM at each corresponding percentile. ADR-006
limits the comparison to measured ratios. The ledger specifies no numeric
kill threshold.
