# B1 at batch > 1 (step 3.4) — REGISTERED 2026-12-06

Status: **registered** (step 3.0). Written by the Integrator (Phase 3 thread), revised after an adversarial review of `3222a36` (CHANGES, 9 items, all taken). `docs/prereg/B1.md` says
Phase 3 "adds its own concurrency list in its own pre-registration": this is that file. D1–D4
(§8) are resolved as recommended on Hashith's standing instruction for Phase 3: **an inference, not a per-item yes**,
as for B3 and B9. D5 is a gate rule and is **not** inferred: it waits for Hashith (§6). The commit
on `main` that carries this header is the registration; changes need a dated amendment.

Ledger row B1, batch > 1. Kill threshold: any divergence ⇒ batching is wrong, no performance
number is valid (ADR-003).

## 1. What stays exactly as B1.md

Everything in B1.md §2–§9 applies unchanged unless a line below says otherwise: pinned model,
weights, tokenizer, the 39 gate prompts (`docs/prereg/b1/gate.jsonl`, sha256 `7d79092…2a2621`),
128 new tokens, greedy with lowest-id ties, parties E, R and O, the prefix-conditioned procedure
(§4), both tiers (§5) with ε = 1.9 for bf16, the arithmetic policy D7 (`math` for fp32,
`mem_efficient` for bf16), malformed-output and wrong-count failures (§3, §8), the EOS rules (§8),
the result record (§9) and the retry rule (§11). B1.md's 2026-12-06 amendment (ADR-017) does not
apply: it covers prefix-cache hits, and prefix caching is off here. R and O stay batch 1 and know
nothing of the schedule: they judge each stream on its own prefix.

Only **E** changes: the engine serves the gate requests **concurrently** through the Phase 3
scheduler (`src/bellows/scheduler.py`: continuous batching, one mixed prefill + decode forward per
step, ADR-014; on-demand blocks; preemption by recompute, ADR-013), max batch 16 sequences, 16-token
blocks (ADR-011), prefill token budget 2,048 per step. Prefix caching is **off** in every run here;
a later performance number with prefix caching on needs its own batched B1 run first.

## 2. Requests

Per prompt, B1.md §8 sends two streams: `ignore_eos=true` then `ignore_eos=false`. Here that is
**78 requests** in a fixed order: gate-00 true, gate-00 false, gate-01 true, … gate-38 false, each
a separate HTTP stream to the same server process, nothing resent. The engine numbers requests in
the order its thread takes them from the inbox; that number is the arrival order the scheduler
uses, and it is recorded per request.

## 3. Runs (D1)

Each tier (strict fp32, bf16) runs both workloads: **four gate runs**.

| Run | Pool | Sending | Intended exercise |
|---|---|---|---|
| **G1 staggered** | 320 blocks (5,120 tokens) | request k+1 is sent when the client has read request k's first token event | joins mid-flight and mixed prefill + decode forwards, without preemption |
| **G2 pressure** | 64 blocks (1,024 tokens) | all 78 sent at once, in order, from one client with 78 concurrent streams | full batches of 16 and preemption with recompute |

Arithmetic from the gate prompts and the pinned tokenizer (2026-12-06). A stream's KV holds at most
prompt + 127 tokens (the last generated token is never fed back): 8–27 blocks per stream. Each
prompt has two streams, so any 16 streams hold at most 2 × (27 + 18 + 18 + 17 + 17 + 17 + 14 + 12)
= **280 blocks**: G1's 320 can never run out, so G1 cannot preempt. Sixteen streams that all run
to 128 tokens hold at least **142 blocks** at the end, more than G2's 64 (EOS could shorten
streams, and their peaks need not coincide, so this makes preemption likely, not certain), and
the largest single stream (27 blocks) fits 64 alone. HTTP timing decides the exact schedule in both runs, so every coverage requirement in §4 is
checked on the **recorded** engine trace, not assumed from the send rule.

## 4. Engine trace and coverage requirements (D3)

The engine writes a trace with the result. Per forward: step number; for each row block, the
request, its kind (`prefill`, `resume`, `decode`) and tokens fed; free blocks after. Per
preemption: the victim, how many tokens it had streamed, the blocks it released and the step.
Per resume: the forward that recomputed it, with tokens fed = its prompt + the tokens it had
streamed, and the first token streamed after it (which B1 judges like every other token). Per
scheduling decision: queue head, running requests and their lengths, free blocks, prefill budget
left, and whether admission stopped and why (`batch_full`, `budget`, `blocks`, `preempted`).

Coverage, checked by script on the trace:

- **G1:** at least one forward with ≥ 2 requests; at least one forward that prefills one request
  while decoding another; at least 30 requests that joined while another was running (the send
  rule makes all 77 likely; 30 is the floor that counts); **zero preemptions**.
- **G2:** at least one forward with 16 requests; at least one preemption. **Every preemption
  event** (a request can be preempted more than once) shows the victim's blocks released (count
  recorded) and is followed, before that victim's next preemption or its `Done`, by its own resume
  forward that fed exactly its prompt + the tokens it had streamed at that preemption; every victim
  then finished. A preemption without its own such resume fails this requirement.
- **Both:** every request ended with `Done`.

## 5. Verdict (D3)

B1.md's validity rules come first and are unchanged: a non-finite O logit (broken oracle), a D7
read-back or environment record that is missing or differs, a missing §9 field, or an invalid
measurement environment makes the run **INVALID**, whatever else happened. Every result lists
every reason that applies, so an invalid run that also diverged says both.

| Condition (first matching row decides) | Verdict |
|---|---|
| Any B1.md validity rule broken (above) | **INVALID**; observed divergences reported alongside; B1.md §11 retry rule |
| Any B1.md failure on any stream (divergence in strict; divergence ≥ ε against R or O in bf16; R-by-O divergence in either tier; malformed stream; wrong token count; non-finite R logit; §8 EOS rule) | **FAIL**, whatever the coverage |
| A §4 coverage requirement missed, including any preemption in G1 (which breaks the pool bound of §3 and means a scheduler or accounting bug) | **INVALID**: the claim was not tested; investigated before any new attempt |
| None of the above | **PASS** |

**3.4 passes when all four runs pass.** No B5 number (bf16) counts before both bf16 runs pass; a
strict pass licenses no bf16 number (B1.md §5).

## 6. Known risk, stated before any code: §8 identity across batches (D5, Hashith's)

B1.md §8 requires a prompt's `ignore_eos=false` stream to equal its `ignore_eos=true` stream up to
the first EOS (or all 128 tokens). Batched, the two streams run in different batches, with
different matmul row counts, and in G2 possibly a recompute prefill instead of step-by-step
decode. In fp32 that should stay below any token flip (Phase 1's E and R already differ this way
and agreed on 4,992 of 4,992 steps). In **bf16** it may flip a near-tie: the failure ADR-017
handled for prefix-cache streams, and the batch-size rounding ADR-008 gives as the reason bf16 has
an allowance at all.

**Proposed ADR-018 (not accepted, Hashith decides):** bf16 tier, batch > 1: §8's identity clause is
replaced as ADR-017 replaced it for warm streams. The `ignore_eos=false` stream is judged by R and
O like any stream (same ε) and must stop at its own first EOS with `eos`, or stream 128 tokens with
`length`. Strict fp32 keeps §8 unchanged.

Rules that hold whatever he decides:
- Each attempt records the sha of the B1 rules in force when it starts (this file, plus an
  amendment if one exists then). Its verdict is computed under those rules and never re-scored
  under a later decision.
- Until an amendment lands, B1.md §8 applies as written. A bf16 run that fails only §8 is
  recorded as **FAIL**. As evidence, the `ignore_eos=false` streams are scored by R and O with a
  cache-off variant of `scripts/b1_warm_judge.py` (the current script requires prefix hits),
  committed before the first bf16 attempt.
- EOS coverage is claimed only from (a) a valid EOS stop observed in a gate stream through the
  batch server, or else (b) the CPU fallback of B1.md §8 driven through the **batch** engine and
  server, with the EOS mutants applied to the batch path and killed. This covers the bf16 case
  where R reaches EOS but E, after an allowed near-tie, does not. Neither ⇒ no EOS claim.

## 7. B5's use of this gate

B5 runs the same scheduler with a 256-block pool and 512–576-token contexts, beyond G2's 64 blocks
and 430-token contexts. B5.md therefore adds its own stream check (B5.md §1). This gate alone does
not cover B5's configuration.

## 8. Sign-off list

| # | Decision | Recommendation |
|---|---|---|
| D1 | Workloads | G1 staggered (320 blocks) and G2 pressure (64 blocks), both tiers |
| D2 | Scheduler settings | max batch 16, prefill budget 2,048, strict FCFS, newest-arrival victim (proposed ADR-019) |
| D3 | Coverage and verdict | §4 on the recorded trace; §5 table |
| D4 | Prefix cache | Off in Phase 3 gate runs |
| D5 | bf16 §8 across batches | Proposed ADR-018 — **waits for Hashith** |

D1–D4: resolved as recommended by inference (header). D5: open.

## 9. Not covered

Sampling; prefix caching with batching; max batch above 16; contexts above 302 + 128 tokens;
timing (B2, B4, B5 own that). The ε calibration covered batches of 1, 4 and 16 left-padded in
transformers, not Bellows' packed batches; ε stays the registered number (B1.md §6), and a bf16
failure at a margin near ε is reported with its margin, not reinterpreted.

## Amendment (DRAFT, not in force) — ADR-018: bf16 `ignore_eos=false` streams at batch > 1

**DRAFT — not in force until Hashith accepts ADR-018.** Prepared on branch `pt/3.4-adr018`; it
lands on main only with his yes. On acceptance the heading becomes `## Amendment YYYY-MM-DD —
ADR-018: ...` with his words recorded here; only that dated heading puts it in force
(`scripts/b1_batch_verdict.py` `adr018_in_force`), and every attempt whose recorded rules commit
lacks it stays scored under §6 as written. Evidence it rests on: uncounted bf16 dry runs
at main `a7b7b81` (2026-12-07) failed only §8's identity clause (G1 7 prompts, G2 14), and the
cache-off judge (`scripts/b1_warm_judge.py`) passed every `ignore_eos=false` stream against R and
O (G1 104 allowed near-ties, largest 0.150; G2 94, largest 0.913; ε = 1.9; 0 failing).

Applies only to the **bf16 tier** of the G1 and G2 runs (§3). Nothing above is edited.

1. Every check of B1.md §3–§8 and of this file applies unchanged to the `ignore_eos=true`
   stream, R-by-O as before, and the coverage of §4.
2. B1.md §8's identity clause (the `ignore_eos=false` stream equals the `ignore_eos=true` stream
   up to its first EOS) is replaced, for the `ignore_eos=false` stream only, by: it is judged by R
   and by O like any stream (same ε, no divergence at or above ε, none incomplete or non-finite),
   and it stops at its own first EOS id with reason `eos`, or streams all 128 tokens with reason
   `length` if it has none. Tool, on the attempt's `captures.json`, from a clean checkout of the
   measured commit: `scripts/with_gpu_lock.sh PYTHON -m scripts.b1_warm_judge RUN_DIR OUT_DIR
   --model-dir MODEL_DIR --epsilon 1.9`.
3. The judge of clause 2 is required for every bf16 attempt. It must have scored that attempt's
   `captures.json` (by hash) with the attempt's ε, from a clean checkout of the measured commit,
   with the pinned model and gate inputs. §5's order then reads: INVALID (the measurement or the
   attempt; then the judge: wrong captures, ε, code or inputs, a non-finite O logit); FAIL (any
   failure other than §8's identity clause, or the judge fails a stream); INVALID (a coverage
   miss); else PASS. If the attempt's recorded rules commit cannot be read, the verdict is
   INVALID (finalize in a full clone). B5.md §1 accepts such a PASS: its precondition reads the
   final `verdict.json`. `python -m scripts.b1_batch_verdict RUN_DIR --mutants-log LOG --eos-judge
   OUT_DIR/warm.json` applies this.
4. The **strict (fp32)** tier keeps §8 unchanged.
