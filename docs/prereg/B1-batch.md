# B1 at batch > 1 (step 3.4) — REGISTERED 2026-12-06

Status: **registered** (step 3.0). Written by the Integrator (Phase 3 thread). `docs/prereg/B1.md`
says Phase 3 "adds its own concurrency list in its own pre-registration": this is that file. D1–D4
(§7) are resolved as recommended on Hashith's standing instruction for Phase 3, **an inference, not a per-item yes**,
as for B3 and B9. D5 is a gate rule and is **not** inferred: it waits for Hashith (§6). The commit
on `main` that carries this header is the registration; changes need a dated amendment.

Ledger row B1, batch > 1. Kill threshold: any divergence ⇒ batching is wrong, no performance
number is valid (ADR-003).

## 1. What stays exactly as B1.md

Everything in B1.md §2–§9 and its 2026-12-06 amendment applies unchanged unless a line below says
otherwise: pinned model, weights, tokenizer, the 39 gate prompts (`docs/prereg/b1/gate.jsonl`,
sha256 `7d79092…2a2621`), 128 new tokens, greedy with lowest-id ties, parties E, R and O, the
prefix-conditioned procedure (§4), both tiers (§5) with ε = 1.9 for bf16, the arithmetic policy
D7 (`math` for fp32, `mem_efficient` for bf16), malformed-output rules, EOS and length rules (§8),
the result record (§9) and the retry rule (§11). R and O stay batch 1 and know nothing of the
schedule: they judge each stream on its own prefix, so a stream is correct or not regardless of
which batch produced it.

Only **E** changes: the engine serves the gate requests **concurrently** through the Phase 3
scheduler (continuous batching, one mixed prefill + decode step per forward, ADR-014; preemption
by recompute, ADR-013). Prefix caching is **off** in every run here; a later performance number
with prefix caching on needs its own batched B1 run first.

## 2. Requests

Per prompt, B1.md §8 sends two streams: `ignore_eos=true` then `ignore_eos=false`. Here that is
**78 requests** in a fixed order: gate-00 true, gate-00 false, gate-01 true, … gate-38 false.
Every request is a separate HTTP stream to the same server process; nothing is resent.

## 3. Runs (D1, D2)

Each tier (strict fp32, bf16) runs both workloads below: **four gate runs**. All use max batch 16
sequences and a 16-token block (ADR-011).

| Run | Pool | Sending | What it must exercise |
|---|---|---|---|
| **G1 staggered** | 256 blocks (4,096 tokens) | request k+1 is sent when request k's first token event arrives | joins mid-flight, mixed prefill + decode steps, no preemption |
| **G2 pressure** | 64 blocks (1,024 tokens) | all 78 sent at once, in order, from one client with 78 concurrent streams | a full batch of 16, preemption and recompute |

Why these numbers (computed from the gate prompts with the pinned tokenizer, 2026-12-06): prompt
lengths are 1–302 tokens; a finished stream holds 9–27 blocks. Any 16 streams together need at
most 217 blocks, so G1's 256 can never run out and G1 cannot preempt. In G2 the first 16 requests
(gate-00…07) each need one block to start and nine at the end: 16 × 9 = 144 > 64, so G2 **must**
preempt. The largest single stream (27 blocks) fits the 64-block pool alone, so every request can
finish. G1's send rule guarantees each request after the first arrives while the one before it is
running (it has one token of 128), so every later request joins mid-flight and its prefill step
also decodes at least one other sequence.

## 4. Coverage record and requirements (D3)

The engine records every step: step number, the request ids prefilled and decoded in it, tokens
fed, free blocks after it, and every preemption (victim, its tokens so far, the step) and resume.
The record is written with the result. A run is **invalid** (not failed) if it misses its
requirement, because then the claim was not tested:

- G1: at least one step with ≥ 2 sequences; at least one step that prefills one request while
  decoding another; zero preemptions (a preemption in G1 means the arithmetic of §3 or the
  scheduler is wrong: invalid and investigated, not retried).
- G2: at least one step with 16 sequences; at least one preemption, and every preempted request
  resumed and finished.
- Both: every request finished with 128 tokens (`ignore_eos=true`) or per §8 (`ignore_eos=false`).

## 5. Pass

A run passes when B1.md's verdict for its tier passes on all 78 streams (§5 strict: zero
divergences for E-by-R, E-by-O, R-by-O; bf16: no divergence at or above ε against either judge)
and §4 is met. **3.4 passes when all four runs pass.** No B5 number (bf16) counts before both
bf16 runs pass; no strict-tier result licenses a bf16 number (B1.md §5).

## 6. Known risk, stated before any code: §8 identity across batches (D5, Hashith's)

B1.md §8 requires a prompt's `ignore_eos=false` stream to equal its `ignore_eos=true` stream up
to the first EOS. With batching, the two streams run in different batches, so their arithmetic
differs (different matmul row counts, and in G2 a recompute prefill instead of step-by-step
decode). In fp32 that should stay below any token flip; Phase 1 E and R already differ this way
and agreed on 4,992 of 4,992 steps. In **bf16** it may flip a near-tie, exactly the failure ADR-017
handled for prefix-cache streams, and ADR-008 names batch-size rounding as the reason bf16 has an
allowance at all.

**Proposed ADR-018 (not accepted, Hashith decides):** in the bf16 tier at batch > 1, §8's
identity clause is replaced as ADR-017 replaced it for warm streams: the `ignore_eos=false` stream
is judged by R and O like any stream (same ε) and must stop at its own first EOS or stream all 128
tokens. Strict fp32 keeps §8 unchanged. **Until Hashith says yes, B1.md §8 applies as written**,
and a bf16 run that fails only §8 is recorded as FAIL, with `b1_warm_judge.py` output kept beside
it as evidence. Nothing is loosened by this file.

## 7. Sign-off list

| # | Decision | Recommendation |
|---|---|---|
| D1 | Workloads | G1 staggered (256 blocks) and G2 pressure (64 blocks), both tiers |
| D2 | Max batch | 16 sequences (scheduler constants, proposed ADR-019) |
| D3 | Coverage | §4 requirements; a run that misses them is invalid, not passed |
| D4 | Prefix cache | Off in Phase 3 gate runs |
| D5 | bf16 §8 across batches | Proposed ADR-018 above — **waits for Hashith** |

D1–D4: resolved as recommended by inference (header). D5: open.

## 8. Not covered

Sampling; prefix caching with batching; max batch above 16; contexts above 302 + 128 tokens;
timing (B2, B4, B5 own that). The ε calibration covered batches of 1, 4 and 16 left-padded in
transformers, not Bellows' packed batches; ε is still the registered number (B1.md §6), and a
bf16 failure at a margin near ε is reported with its margin, not reinterpreted.
