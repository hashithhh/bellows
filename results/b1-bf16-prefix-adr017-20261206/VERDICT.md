# b1-bf16-prefix-adr017-20261206: PASS under the B1.md ADR-017 amendment

Registered: `docs/prereg/B1.md` @ `a492687` (amendment 2026-12-06, ADR-017 accepted by Hashith).
Run valid (`summary.json`: 60.00 W cap, powerd inactive, clean tree at `c90cb43`).

Clause 3 of the amendment applies: `b1.json`'s verdict is "fail" **only** through §8 on warm
streams, and the warm judge passes.

- Cold streams (`b1.json`): E-by-R and E-by-O 0 failing steps of 4,992, 51 allowed near-ties
  (largest 0.715 < ε 1.9); R-by-O 0. Length checks pass.
- Failures in `b1.json`: exactly 6, all "EOS check failed" (gate-24, 25, 29, 30, 31, 38): the warm
  stream differs from the cold one, no EOS reached. Nothing else fails or is invalid.
- Warm streams (`warm/warm.json`, `scripts/b1_warm_judge.py`): E-by-R and E-by-O 0 failing steps
  of 4,992, 53 allowed near-ties per judge (largest 0.715), EOS/length correct 39/39.
- Prefix reuse: warm requests reused 73 blocks, every one ≥ the required ⌊(len−1)/16⌋; 351 LRU
  evictions recorded (64-block pool).
- Every E stream (cold and warm) is token-identical to `b1-bf16-prefix-20261206`'s.

RTX 4050 Laptop, driver 595.99.02, CUDA 13.2, torch 2.15.0+cu132, Qwen3-0.6B @ c1899de, bf16
(mem_efficient SDPA), batch 1, 39 gate prompts × 128 tokens, 1 run (deterministic greedy).
With `b1-strict-prefix-20261206` (fp32, warm = cold, PASS), this satisfies B9.md §1.
