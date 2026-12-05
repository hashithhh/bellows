# Spec: `src/bellows/engine.py` (Phase 1, owner: Hashith)

Contract, not design. Proposed on 2026-12-05. Hashith may change any signature
before he starts; the tests change with it in the same commit.

ADR-009: one engine thread owns the model, the GPU and the KV cache. Everyone else talks to it
through queues. That keeps a forward pass, which blocks for milliseconds to seconds, out of the
server's event loop, and it means the cache needs no lock. Phase 1 runs one request at a time;
Phase 3 turns this loop into the scheduler. The contract below is written to survive that change,
except where marked *Phase 1*: E6 and the "Not in Phase 1" list.

## Interface (signatures only)

```python
class Engine:
    def __init__(self, model: Qwen3, *, max_len: int, eos_ids: Collection[int]): ...
    def start(self) -> None: ...                     # starts the engine thread
    def stop(self, timeout: float = 10.0) -> None: ...
    def is_alive(self) -> bool: ...
    def submit(self, prompt_ids: Sequence[int], max_new_tokens: int, *,
               ignore_eos: bool = False) -> Request: ...

class Request:
    id: int
    events: queue.Queue                              # Token ... then exactly one Done

@dataclass(frozen=True)
class Token:
    token_id: int

@dataclass(frozen=True)
class Done:
    reason: str            # "eos" | "length" | "error" | "cancelled"
    error: str | None
    t_submit: float        # time.perf_counter() seconds, engine side
    t_first_token: float | None
    t_done: float
```

`model` follows `docs/specs/model-qwen3.md`. The engine takes the argmax of the last-position
logits (greedy only, ADR-010; ties to the lowest id, as in the reference).

## Semantics

- `submit` validates on the caller's thread and raises `ValueError` there, before anything is
  queued: empty prompt, `max_new_tokens < 1`, a token id outside `[0, vocab_size)`, or
  `len(prompt_ids) + max_new_tokens > max_len`. A valid request is queued and returned at once.
- For each request the engine pushes one `Token` per generated token, in order, then exactly one
  `Done`. Nothing follows a `Done`.
- It stops after `max_new_tokens` tokens (`reason="length"`), or, unless `ignore_eos`, right after
  pushing the first token in `eos_ids` (`reason="eos"`). The EOS token is pushed
  (docs/prereg/B1.md §8, D5).
- Timing fields are engine-internal diagnostics (bench/prereg/1.4.md); client-side TTFT is
  measured elsewhere. `t_submit ≤ t_first_token ≤ t_done`.

## Invariants and the tests that hold them (`tests/contract/test_engine.py`)

| # | Invariant | Test |
|---|---|---|
| E1 | With `ignore_eos`, the tokens equal the transformers oracle's greedy tokens (CPU, fp32, tiny model) | `test_e1_tokens_match_oracle` |
| E2 | EOS stops right after the first EOS token, which is pushed; length stops at exactly `max_new_tokens` | `test_e2_eos_and_length` |
| E3 | Every model call runs on one thread, the engine's, not the caller's | `test_e3_one_thread_owns_the_model` |
| E4 | Requests submitted at once from several threads each get exactly their own tokens | `test_e4_concurrent_submits_are_isolated` |
| E5 | A request that fails inside the engine ends with `Done("error", …)`; the engine keeps serving | `test_e5_error_is_per_request` |
| E6 | *Phase 1.* Each request gets a fresh cache: back-to-back requests whose total exceeds `max_len` all succeed | `test_e6_cache_is_per_request` |
| E7 | `t_submit ≤ t_first_token ≤ t_done` | `test_e7_timing_order` |
| E8 | `stop()` ends the thread within its timeout; unfinished requests get `Done("cancelled")`; `submit` afterwards raises `RuntimeError` | `test_e8_stop` |

## Failure modes

| # | Condition | Behaviour | Test |
|---|---|---|---|
| F1 | Invalid request (see `submit`) | `ValueError` from `submit`; the engine is unaffected | `test_f1_submit_validates` |
| F2 | Exception inside a forward pass | That request gets `Done("error", message)`; the next is served (E5) | `test_e5_error_is_per_request` |
| F3 | `submit` after `stop()` or before `start()` | `RuntimeError` | `test_e8_stop`, `test_f3_submit_before_start` |

## Not in Phase 1

Batching, a scheduler, preemption (Phase 3). Cancelling a request when its HTTP client
disconnects: in Phase 1 an abandoned request runs to its length limit and holds the engine until
then. That limit is stated here so nobody assumes otherwise.

## How the tests run

They skip until `bellows.engine` and `bellows.model.qwen3` exist. Two models drive them: a tiny
fp32 checkpoint from `tests/contract/conftest.py` for correctness (E1, E4, E6), and a scripted
fake model (`tests/contract/fakes.py`) that emits a chosen token sequence, optionally slowly or
with an injected failure. The fake follows the model interface only, so it works with any engine
that keeps to this spec.

The correctness checkpoint has its projection weights scaled by 8 (`LIVELY_SCALE`). At the default
initialisation the tiny model mostly repeats its last input token, and a token-level test passes
for an engine that feeds the wrong token: measured 2026-12-05, such an engine passed every engine
and server test. With the scaling, E1, E4, E6 and S1 catch it. Prompts are drawn until every
greedy step has an oracle margin of at least 1e-3, so agreement is not luck at a near-tie.
