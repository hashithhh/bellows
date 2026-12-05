# Spec: `src/bellows/reference.py` (Phase 1, owner: Hashith)

Contract, not design. Proposed on 2026-12-05; Hashith may change any signature
before he starts, and the tests change with it in the same commit.

The reference is B1's judge (ADR-008; docs/prereg/B1.md §3–§4): greedy decoding defined as
plainly as possible, with no cache, batch 1 and fp32, so that a wrong answer from the engine
cannot also be the reference's answer for the same reason. It is slow on purpose: every step
reruns the whole sequence. It shares `model/qwen3.py` with the engine, so it cannot catch a bug
in the forward pass; B1's comparison against transformers does that (B1.md §3).

## Interface (signatures only)

```python
def greedy(model: Qwen3, prompt_ids: Sequence[int], max_new_tokens: int, *,
           eos_ids: Collection[int] = ()) -> list[int]: ...

def score(model: Qwen3, prompt_ids: Sequence[int], continuation: Sequence[int], *,
          top_k: int = 5) -> list[StepScore]: ...

@dataclass(frozen=True)
class StepScore:
    token: int                 # continuation[i]
    token_logit: float         # the judge's logit for that token
    top_ids: list[int]         # the judge's top_k ids, best first; ties: lower id first
    top_logits: list[float]    # their logits, same order
    all_finite: bool           # every logit at this position (the whole row) is finite
```

`model` is anything with the `model/qwen3.py` forward interface
(`model(input_ids, cache=None, *, all_logits=False)`), loaded in fp32.

## Semantics

- `greedy`: appends `argmax` of the last-position logits, `max_new_tokens` times, and returns the new
  tokens only. Ties go to the lowest id. With a non-empty `eos_ids` it stops right after emitting
  the first token in `eos_ids`, and that token is the last element returned (B1.md §8, D5). An
  empty `eos_ids` never stops early: this is the `ignore_eos` mode B1 uses.
- `score`: for each `i`, the judge's view of step `i` given `prompt_ids + continuation[:i]`. This is
  the prefix-conditioned verification in B1.md §4, and B1-bf16 needs it for its margins
  (`top_logits[0] - token_logit`).
- `all_finite` covers the whole vocabulary row, not only the values returned. B1 fails on a
  non-finite logit from R (B1.md §3), and a `-inf` at a low rank never reaches `top_logits`.
  *(Added 2026-12-05 after review of the B1 harness, which passed a lower-ranked `-inf`.)*
- Both are pure: no state kept between calls, inputs not mutated.

## Invariants and the tests that hold them (`tests/contract/test_reference.py`)

| # | Invariant | Test |
|---|---|---|
| R1 | Refuses a model whose floating-point weights (parameters and buffers) are not all fp32, including an fp32 model with a single bf16 parameter or buffer | `test_r1_refuses_non_fp32` (3 cases) |
| R2 | No cache, full recompute: every model call has no cache and exactly the sequence so far (prompt plus tokens before that step); one call per step; no cache is ever created | `test_r2_greedy_recomputes_everything`, `test_r2_score_recomputes_everything` |
| R3 | `greedy` equals the transformers oracle's greedy tokens (fp32, forward + argmax, no `generate()`) | `test_r3_greedy_matches_oracle` |
| R4 | Scoring its own greedy output: every step's token is its top-1 | `test_r4_score_of_greedy_is_top1` |
| R5 | `score` on an arbitrary continuation matches oracle logits at every prefix | `test_r5_score_matches_oracle_on_any_continuation` |
| R6 | EOS: stops right after the first EOS token, which is returned | `test_r6_eos_stops_after_emitting` |
| R7 | Lengths: exactly `max_new_tokens` tokens without EOS; `0` gives `[]` | `test_r7_lengths` |
| R8 | Inputs are not mutated | `test_r8_inputs_not_mutated` |
| R9 | Ties go to the lowest id, in `greedy` and in `top_ids` order | `test_r9_tie_break_lowest_id` |
| R10 | `all_finite` is false exactly at the steps whose logit row holds a NaN or ±inf, even at a rank below `top_k` | `test_r10_all_finite_covers_the_whole_row` |

The tests check that R3 is not a coin toss: the oracle's smallest greedy margin on the fixture
prompts must be at least 100× the tolerance (measured 0.017 against 1e-5 on 2026-12-05), or the
test errors with that message instead of passing by luck.

## Failure modes

| # | Condition | Behaviour | Test |
|---|---|---|---|
| E1 | Empty `prompt_ids` (nothing to predict from) | `ValueError` | `test_e1_empty_prompt` |
| E2 | `max_new_tokens < 0`, `top_k < 1` | `ValueError` | `test_e2_bad_counts` |
| E3 | Non-fp32 model (R1) | `ValueError` | `test_r1_refuses_non_fp32` |

Token ids outside the vocabulary are rejected by the model (model spec F2), not here.

## Cost

`greedy` on a prompt of `P` tokens makes `n` forwards of lengths `P … P+n-1`, so its cost is
quadratic in `n`. For B1 on the GPU that is at most 302 + 128 tokens per forward, 128 forwards per
prompt. That is the price of a judge with nothing to get wrong.
