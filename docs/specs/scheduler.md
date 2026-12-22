# Spec: `src/bellows/scheduler.py` and `src/bellows/batch_engine.py` (Phase 3)

Contract, not design. Drafted 2026-12-06 (Phase 3); owner check pending.
Policy and constants: `bench/prereg/B5.md` §2 (ADR-019); preemption by recompute
(ADR-013); one mixed prefill + decode forward per step, no chunked prefill (ADR-014); one engine
thread owns model, pool and scheduler (ADR-009).

## Interface

```python
class Scheduler:
    def __init__(self, pool: KVPool, *, max_batch: int = 16, token_budget: int,
                 static: bool = False): ...  # static: 4.2 baseline, see SC9
    def check(self, prompt_len: int, max_new_tokens: int) -> None: ...   # ValueError if never fits
    def add(self, seq: Sequence) -> None: ...
    def schedule(self) -> Step: ...      # reserves blocks; preempts; admits
    def finish(self, seq: Sequence) -> None: ...
    def has_work(self) -> bool: ...

class BatchEngine:                       # same caller contract as bellows.engine.Engine
    def __init__(self, model, *, max_len, eos_ids, kv_pool, max_batch=16,
                 token_budget=None, trace=False, static=False): ...
    start, stop, is_alive, submit        # submit also refuses what the pool/budget never holds
    stats: dict                          # steps, preemptions, max_batch_seen
    trace: list[dict] | None             # B1-batch §4, B5 §4 records
    metrics: EngineMetrics               # 4.8, docs/specs/metrics.md
    def run_on_engine_thread(self, fn, timeout=60.0): ...  # 4.5: result or error to the caller
    on_step: Callable[[BatchEngine], None] | None          # 4.5: B4/B6 hook at the end of each step
    def queue_depth(self) -> int: ...                       # waiting + inbox requests

class Qwen3:
    def forward_batch(self, batch: list[tuple[Tensor, cache]]) -> Tensor: ...  # [len(batch), V]
```

## Invariants and tests

| # | Invariant | Test |
|---|---|---|
| SC1 | Admission in arrival order, up to `max_batch` | `tests/contract/test_scheduler.py::test_sc1…` |
| SC2 | Strict FCFS: a head that does not fit blocks smaller followers; admission needs free blocks for tokens + 1 (boundary: 2 vs 3 blocks for a 32-token prompt) | `test_sc2…` |
| SC3 | Budget counts prefill tokens only (boundary: a head equal to the whole budget is admitted beside a decode) | `test_sc3…` |
| SC4 | Victim is the newest running; it requeues at its arrival position and resumes with prompt + streamed | `test_sc4…`, `test_sc5…` |
| SC6 | `check` refuses what the pool or budget can never hold | `test_sc6…` |
| SC7 | Random loads: all finish, pool ends empty, oldest never preempted while a younger runs, admitted = first k waiting, head at stop never eligible | `test_sc7…` (20 seeds), `test_sc8…` (they preempted) |
| SC9 | `static=True` (4.2 naive static-batching baseline, 2026-12-07): no admission while any sequence is running (`admit_stop == "static"`); once the batch drains, the next one forms in one step in FCFS order under the same budget and block rules | `test_sc9…`, `test_sc10…` (random loads finish, pool ends empty), `tests/contract/test_batch_engine.py::test_b15…` (oracle-exact streams, no forward mixes prefill into a running batch) |
| PR1 | (4.5) Each step runs inside host ranges `bellows.schedule`, `bellows.forward.{prefill,decode,mixed}` (by the step's rows), `bellows.sample`; `run_on_engine_thread` runs between steps on the engine thread, returns the value or re-raises the error in the caller without killing the engine, and refuses once stopped. Reason: torch.profiler records only the thread that started it (checked 2026-12-07, torch 2.15) | `tests/test_bench_b6.py` |
| PR2 | (review of PR 3) `run_on_engine_thread` raises `RuntimeError` when the engine stopped before running the call, and `TimeoutError` when the call had not started by the timeout (it is then skipped, never run late). `on_step`, if set (through `run_on_engine_thread`), runs on the engine thread at the end of every step, a failed one too; if it raises it is removed and its error kept in `on_step_error`. `queue_depth()` = waiting list + inbox requests. While a profiler records, each request's own work (input copy, id check, positions, KV gather, attention, KV write) runs in `bellows.seq.{prefill,decode}` (`qwen3.role_range`); with none it adds nothing. The TTFT histogram uses the submit time the engine copied, not the caller's request; a failed step and a stop refresh the gauges | `tests/test_bench_b6.py`, `tests/contract/test_batch_engine.py` B16–B20 |
| MB1 | `forward_batch` = each sequence's own `forward` up to rounding; single-sequence `forward` unchanged | `tests/contract/test_model_qwen3.py::test_mb1…` |
| BE1–BE8 | Batch engine: oracle-exact under concurrency and preemption (resume fed prompt + streamed ids, token for token), mid-flight joins, EOS/length with exact stream and reason (EOS on the last allowed token is `eos`), one thread, per-step errors, validation and stop, timing order | `tests/contract/test_batch_engine.py` |
| BE9–BE13 | The worker owns an immutable copy of each request's prompt, length and EOS flag; logits of the wrong shape fail the step; a dead worker closes admission and answers every accepted request with `error`, wherever it was (inbox, scheduler, or between); a busy inbox cannot hold back a step (each turn takes at most what was queued when it began); a preemption's time is when it happened and a forward's is just before the call | `test_b9…`–`test_b13…` |
| TR | Trace (B1-batch §4, B5 §4): `arrive` (prompt ids, `t_submit` equal to the Done event's), `preempt` (step, time of preemption, streamed ids, blocks released), `decision`, `forward` (step, time just before the call, free blocks after reservation, per row arrival / kind / count / ids fed), `tokens`, `finish` | `tests/test_b1_batch_coverage.py`, `tests/test_bench_b5.py` |
| B1 | B1-strict CPU through the batch engine and server, staggered and all at once (preempting) | `tests/b1/test_b1_cpu.py[batch-*]` |

## Known limits

A forward that raises fails every request in that step (E5 holds per step). Packed rows are not
bitwise equal to the same sequence run alone: every projection sees a different row count, so fp32
rounding differs (about 3e-7 on CPU, 5e-5 on the GPU `math` backend in the 3.0 premise check). A
greedy step whose top-two margin is that small can pick a different token than the sequential
engine. B1 at batch > 1 judges E against R and O (B1.md §4), not against the sequential engine,
so such a step is a strict-tier divergence and fails the gate; the GPU strict runs decide whether
the pinned checkpoint has one. No chunked prefill:
a prompt longer than the budget is refused at submit. Prefix caching is not supported by the batch
engine yet (Phase 3 gate runs have it off, B1-batch D4).
