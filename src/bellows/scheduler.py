# Phase 4 (4.2, 2026-12-07): `static` mode, the naive static-batching baseline.
"""Continuous-batching policy: which sequences run in the next step (3.1, 3.3).

Spec: docs/specs/scheduler.md. Pure bookkeeping over the KV pool: no model, no thread. The batch
engine asks for a step, runs it as one forward (ADR-014), then reports finished sequences.

Policy (bench/prereg/B5.md §2; ADR-013; constants proposed as ADR-019):
- Admission is strict FCFS by original arrival: if the oldest waiting sequence does not fit,
  nobody behind it is admitted. Skipping it would let a stream of small requests starve a big one.
- Blocks are taken on demand, one step at a time. A sequence is admitted only if the pool can
  hold its tokens so far plus one more, so it is not preempted by its own first decode step.
- When a running sequence needs a block and none is free, the most recently arrived running
  sequence is preempted (recompute: its blocks are freed and it waits again at its original
  arrival position). The oldest is therefore never the victim while a younger one runs, and it
  always fits the pool alone (Scheduler.check refuses anything bigger), so it always progresses.
- No admission in a step that preempted: the blocks just freed belong to the sequences that
  were already running.

`static=True` is the naive static-batching baseline (4.2), not a policy Bellows serves with: a
batch is admitted only when nothing is running, and nothing joins it until every member has
finished. Same pool, same forward, same FCFS order; only mid-flight joins are switched off, so
B2's continuous/static ratio measures exactly what joining between steps buys.
"""

from __future__ import annotations

import bisect
import time
from dataclasses import dataclass, field

from bellows.kv.block_table import PagedKVCache


@dataclass(eq=False)
class Sequence:
    arrival: int                 # admission and victim order; unique and increasing
    prompt_ids: list[int]
    max_new_tokens: int
    ignore_eos: bool = False
    generated: list[int] = field(default_factory=list)
    cache: PagedKVCache | None = None
    preemptions: int = 0
    payload: object = None       # the engine's request; the scheduler never looks at it

    def to_feed(self) -> list[int]:
        """Tokens the next forward must feed: everything not in the cache yet."""
        if self.cache is None or len(self.cache) == 0:
            # A first prefill, or a resume after preemption: recompute prompt + generated. The
            # last generated token was streamed but never fed, so its logits are the next token's.
            return self.prompt_ids + self.generated
        return [self.generated[-1]]


@dataclass
class Step:
    prefill: list[Sequence]      # fed prompt (+ generated, on resume) this step
    decode: list[Sequence]       # fed their last generated token this step
    preempted: list[Sequence]    # sent back to waiting before this step ran
    # Why admission stopped, for the trace (B1-batch §4, B5 §4): "empty", "batch_full",
    # "budget", "blocks" or "preempted"; and the prefill budget it left.
    admit_stop: str = "empty"
    budget_left: int = 0
    # State after decode reservations, before admission; and when admission stopped, which is
    # what B5 §5's passed-over check reads (the head then waiting must not have been eligible).
    snapshot: dict = field(default_factory=dict)
    at_stop: dict = field(default_factory=dict)
    released: dict = field(default_factory=dict)   # victim arrival -> blocks it freed
    # victim arrival -> perf_counter_ns when it was preempted: B5 §4's waiting interval starts here
    preempted_ns: dict = field(default_factory=dict)

    @property
    def batch(self) -> list[Sequence]:
        return self.decode + self.prefill


class Scheduler:
    def __init__(self, pool, *, max_batch: int = 16, token_budget: int, static: bool = False):
        if max_batch < 1 or token_budget < 1:
            raise ValueError("max_batch and token_budget must be at least 1")
        self.pool = pool
        self.block_size = pool.block_size
        self.max_batch = max_batch
        # Prefill tokens per step. Decode tokens are not counted: with them a long resume could
        # wait behind a full batch of decodes forever. Set to max context, so with no chunked
        # prefill (ADR-014) any single sequence fits a step.
        self.token_budget = token_budget
        self.static = static
        self.waiting: list[Sequence] = []   # sorted by arrival
        self.running: list[Sequence] = []   # sorted by arrival

    def blocks_for(self, tokens: int) -> int:
        return -(-tokens // self.block_size)

    def check(self, prompt_len: int, max_new_tokens: int) -> None:
        """Refuse a request the pool or a step could never hold alone (else it would wait forever)."""
        total = prompt_len + max_new_tokens
        if self.blocks_for(total) > self.pool.allocator.num_blocks:
            raise ValueError(f"{total} tokens need {self.blocks_for(total)} blocks; the pool has "
                             f"{self.pool.allocator.num_blocks}")
        if total > self.token_budget:
            raise ValueError(f"{total} tokens exceed the step token budget {self.token_budget}")

    def add(self, seq: Sequence) -> None:
        bisect.insort(self.waiting, seq, key=lambda s: s.arrival)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def _missing(self, seq: Sequence, t: int) -> int:
        """Blocks seq's cache must still allocate to hold t more tokens."""
        return max(self.blocks_for(len(seq.cache) + t) - len(seq.cache.block_ids), 0)

    def schedule(self) -> Step:
        step = Step(prefill=[], decode=[], preempted=[])
        free = self.pool.allocator
        for seq in list(self.running):          # oldest first
            if seq.cache is None:               # preempted earlier in this loop as a victim
                continue
            while self._missing(seq, 1) > free.num_free:
                victim = self.running[-1]
                if victim is self.running[0]:
                    # Unreachable while check() holds: the oldest alone always fits.
                    raise RuntimeError("the oldest sequence does not fit the pool alone")
                step.preempted_ns[victim.arrival] = time.perf_counter_ns()
                step.released[victim.arrival] = self._preempt(victim)
                step.preempted.append(victim)
                if victim is seq:
                    break
            else:
                seq.cache.reserve(1)
                step.decode.append(seq)
        budget = self.token_budget
        busy = bool(self.running)               # before this step's admissions
        head = self.waiting[0] if self.waiting else None
        step.snapshot = {
            "waiting": [s.arrival for s in self.waiting],
            "head": None if head is None else head.arrival,
            "head_tokens": None if head is None else len(head.prompt_ids) + len(head.generated),
            "running": [[s.arrival, len(s.cache)] for s in self.running],
            "free_blocks": free.num_free,
            "budget": budget,
        }
        if step.preempted:
            step.admit_stop = "preempted"
        elif self.static and busy:
            step.admit_stop = "static"          # the current batch has not drained yet
        else:
            while True:
                if not self.waiting:
                    step.admit_stop = "empty"
                    break
                if len(self.running) >= self.max_batch:
                    step.admit_stop = "batch_full"
                    break
                seq = self.waiting[0]
                n = len(seq.prompt_ids) + len(seq.generated)
                # Strict FCFS: if the head does not fit, nobody overtakes it.
                if n > budget:
                    step.admit_stop = "budget"
                    break
                if self.blocks_for(n + 1) > free.num_free:
                    step.admit_stop = "blocks"
                    break
                self.waiting.pop(0)
                seq.cache = PagedKVCache(self.pool, len(seq.prompt_ids) + seq.max_new_tokens)
                seq.cache.reserve(n)
                bisect.insort(self.running, seq, key=lambda s: s.arrival)
                step.prefill.append(seq)
                budget -= n
        step.budget_left = budget
        head = self.waiting[0] if self.waiting else None
        step.at_stop = {
            "head": None if head is None else head.arrival,
            "head_tokens": None if head is None else len(head.prompt_ids) + len(head.generated),
            "running_count": len(self.running),
            "free_blocks": free.num_free,
            "budget_left": budget,
        }
        return step

    def _preempt(self, seq: Sequence) -> int:
        """Send seq back to waiting; returns how many blocks it freed."""
        freed = len(seq.cache.block_ids)
        seq.cache.release()
        seq.cache = None
        seq.preemptions += 1
        self.running.remove(seq)
        self.add(seq)
        return freed

    def finish(self, seq: Sequence) -> None:
        """seq is done (or failed): free its blocks and forget it."""
        if seq.cache is not None:
            seq.cache.release()
            seq.cache = None
        if seq in self.running:
            self.running.remove(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)
