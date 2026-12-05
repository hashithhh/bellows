# b1-bf16-prefix-20261206: FAIL (correction)

The commit that added this result (`git log -- results/b1-bf16-prefix-20261206`) and its merge
into `main` say "PASS". **That is wrong.** `b1.json` → `summary.verdict` is **"fail"**. I merged
before reading the verdict. History is not rewritten; this file is the correction.

What failed: the §8 check on 6 of 39 gate prompts (gate-24, 25, 29, 30, 31, 38). With the prefix
cache on, each prompt's second stream (ignore_eos=false) reuses the first stream's blocks and
prefills only the uncached tail. In bf16 that is a different computation, and the two streams
diverged. §8 requires them to be identical when no EOS is reached.

What passed: every token comparison of the judged (first, cold) streams: E-by-R and E-by-O 0
divergent steps of 4,992, 51 allowed near-ties (largest margin below ε = 1.9); R-by-O 0. Warm
requests reused exactly the required 73 blocks. The fp32 run with the prefix cache on
(`b1-strict-prefix-20261206`) passed in full, warm streams identical to cold ones.

First divergence of each warm stream from its cold stream, judged with R's stored fp32 logits at
that step (the context up to the step is identical in both streams):

| prompt | prompt tokens | reused blocks | step | cold token | warm token | R top-1 | R margin top-1 − warm |
|---|---|---|---|---|---|---|---|
| gate-24 | 148 | 9 | 7 | 429 | 1380 | 1380 | 0 (warm = R's choice) |
| gate-25 | 137 | 8 | 6 | 62510 | 7525 | 62510 | 0.0134 |
| gate-29 | 146 | 9 | 26 | 1035 | 1410 | 1410 | 0 (warm = R's choice) |
| gate-30 | 302 | 18 | 25 | 7578 | 572 | 7578 | 0.131 |
| gate-31 | 138 | 8 | 0 | 14561 | 19716 | 19716 | 0 (warm = R's choice) |
| gate-38 | 33 | 2 | 19 | 432 | 279 | 432 | 0.021 |

Every first divergence is at a near-tie far below ε = 1.9; in three the warm stream took R's
choice where the cold stream had taken an allowed near-tie. That is what bf16 rounding predicts,
and the fp32 run rules out a cache bug. It does not change the registered verdict: the warm
streams after their first divergence were never judged. B9.md §1 says a failure here stops
Phase 2 before any B9 number. Decision for Hashith (Progress Log, 2026-12-06).
