# ADR-017 evidence: the bf16 cache-hit streams judged by R and O

**Status: exploratory evidence for a decision, not a B1 result.** It does not change the
registered verdict of `results/b1-bf16-prefix-20261206`, which stays **FAIL** (see its
`VERDICT.md`). ADR-017 is proposed, not accepted.

What it is: `scripts/b1_warm_judge.py` at `44a3e08`, run on the recorded bytes of
`b1-bf16-prefix-20261206` (`captures.json`, ignore_eos=false = the warm stream that reused the
cold stream's blocks). Fresh R (Bellows reference, fp32, math SDPA) and O (transformers fp32,
eager) parties scored all 39 warm streams; each was judged like a cold stream: E-by-R and
E-by-O with ε = 1.9, and it must stop at its own first EOS.

```
scripts/with_gpu_lock.sh .../cudaenv/bin/python -m scripts.b1_warm_judge \
  results/b1-bf16-prefix-20261206 <out> --model-dir .../qwen3-0.6b-c1899de --epsilon 1.9
```

RTX 4050 Laptop, driver 595.99.02, CUDA 13.2, torch 2.15.0+cu132, Qwen3-0.6B @ c1899de. Times
nothing, so the power cap does not apply; nvidia-powerd was inactive.

## Result

| | cold streams (registered run) | warm streams (this run) |
|---|---|---|
| failing steps, E-by-R and E-by-O | 0 of 4,992 each | **0 of 4,992 each** |
| allowed near-ties (per judge) | 51 | 53 |
| largest allowed margin | 0.715 | 0.715 |
| EOS / length correct | yes | yes (39/39) |

R's own greedy continuations in this run equal the registered run's, token for token (R is
deterministic across runs). The six prompts whose warm stream differs from its cold stream
(gate-24, 25, 29, 30, 31, 38) all pass: every step where they leave R's top-1 is a near-tie
(largest 0.131).
