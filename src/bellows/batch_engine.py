# Phase 4 (4.2, 2026-12-07): `static` passes through to the scheduler.
# Phase 4 (4.8, 2026-12-07): `metrics` gauges and histograms for GET /metrics.
# Phase 4 (4.5, 2026-12-07): profiler ranges around schedule, forward and sampling.
# Phase 4 (review of PR 3, 2026-12-07): engine-owned submit time for the TTFT
# histogram, run_on_engine_thread raises when its call never ran, gauges after a failed step,
# queue depth counts requests only, and the `on_step` hook that bounds B6's profiler window.
"""The continuous-batching engine thread (3.1–3.3): many requests share each forward.

Spec: docs/specs/scheduler.md. Same caller-side contract as `bellows.engine.Engine` (submit,
Token events, one Done), so the server serves either. ADR-009 still holds: only this thread
touches the model, the pool and the scheduler. Each loop turn takes new arrivals off the inbox,
asks the scheduler for a step, runs it as one `forward_batch` (prefills and decodes together,
ADR-014) and streams one token per sequence in it.

The Phase 1/2 `Engine` is untouched and stays the sequential baseline.
"""

from __future__ import annotations

import itertools
import queue
import threading
import time
from collections.abc import Collection, Sequence as Seq
from dataclasses import dataclass

import torch
from torch.profiler import record_function

from bellows.engine import Done, Request, Token, _Control
from bellows.metrics import EngineMetrics
from bellows.model.qwen3 import role_range
from bellows.scheduler import Scheduler, Sequence

_STOP = object()


@dataclass
class BatchRequest(Request):
    t_submit_ns: int = 0     # perf_counter_ns at submit: B5's waiting intervals start here


class BatchEngine:
    def __init__(self, model, *, max_len: int, eos_ids: Collection[int], kv_pool,
                 max_batch: int = 16, token_budget: int | None = None, trace: bool = False,
                 static: bool = False):
        self.model = model
        self.max_len = max_len
        self.eos_ids = frozenset(int(i) for i in eos_ids)
        self.vocab_size = model.config.vocab_size
        self.device = next(model.parameters()).device
        self.pool = kv_pool
        # Budget defaults to max_len: with no chunked prefill any one sequence fits a step.
        self.scheduler = Scheduler(kv_pool, max_batch=max_batch,
                                   token_budget=max_len if token_budget is None else token_budget,
                                   static=static)
        self.stats = {"steps": 0, "preemptions": 0, "max_batch_seen": 0}
        self.metrics = EngineMetrics()      # read by the server's GET /metrics (4.8)
        # B1-batch §4 and B5 §4 read this; recording costs a dict per step, so it is opt-in.
        self.trace: list[dict] | None = [] if trace else None
        self._inbox: queue.Queue = queue.Queue()
        self._ids = itertools.count()
        self._arrivals = itertools.count()   # engine-thread order: the scheduler's arrival
        self._thread: threading.Thread | None = None
        self._stopping = threading.Event()
        self._lock = threading.Lock()        # open/closed state together with the inbox put
        self._open = False
        # Every accepted request until its Done is sent, whichever list it is in (or none, between
        # inbox and scheduler): a crashed worker answers each of them (guarded by _lock).
        # Keyed by object identity, which the caller cannot change (request.id it can).
        self._unanswered: dict[int, BatchRequest] = {}
        self._queued = 0                     # requests in the inbox, not controls (guarded by _lock)
        # Called on this thread at the end of every step (also a failed one), with the engine: B4
        # reads queue depth there and B6 enters and leaves its profiler there, so a window is
        # exact steps even when its last step drains the cohort. None in normal serving. Set and
        # cleared through run_on_engine_thread; if it raises it is removed, its error kept in
        # on_step_error, and serving carries on.
        self.on_step = None
        self.on_step_error: BaseException | None = None

    def start(self) -> None:
        with self._lock:
            if self._thread is not None:
                raise RuntimeError("engine already started")
            self._thread = threading.Thread(target=self._run, name="bellows-batch-engine",
                                            daemon=True)
            self._open = True
            self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        with self._lock:
            self._open = False
        self._stopping.set()
        self._inbox.put(_STOP)
        if self._thread is not None:
            self._thread.join(timeout)

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def run_on_engine_thread(self, fn, timeout: float = 60.0):
        """Run fn on the engine thread between steps; return its result or raise its error here.

        For things that must happen on that thread: torch.profiler records only the thread it was
        started on (checked 2026-12-07 on torch 2.15: a profiler entered on another thread saw
        none of this thread's ranges), so B6 starts and stops its profiler through this.
        """
        if threading.current_thread() is self._thread:
            return fn()      # already between steps on the engine thread: queueing would deadlock
        box = {"state": "queued"}
        guard = threading.Lock()

        def call():
            with guard:
                if box["state"] == "abandoned":   # the caller timed out: never run it late
                    return
                box["state"] = "running"
            try:
                box["value"] = fn()
            except BaseException as e:  # noqa: BLE001 - re-raised in the caller, not the engine
                box["error"] = e
            box["state"] = "ran"

        control = _Control(call)
        with self._lock:
            if not self._open:
                raise RuntimeError("engine is not running")
            self._inbox.put(control)
        if not control.done.wait(timeout):
            with guard:
                if box["state"] == "queued":
                    box["state"] = "abandoned"
                    raise TimeoutError("engine thread did not start the call in time; it will "
                                       "not run")
            raise TimeoutError("the call started on the engine thread but did not finish in time")
        if box["state"] != "ran":
            # Set without running: the engine stopped first (_cancel_all).
            raise RuntimeError("engine stopped before running the call")
        if "error" in box:
            raise box["error"]
        return box["value"]

    def submit(self, prompt_ids: Seq[int], max_new_tokens: int, *,
               ignore_eos: bool = False) -> BatchRequest:
        prompt = [int(t) for t in prompt_ids]
        if not prompt:
            raise ValueError("prompt_ids is empty")
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, got {max_new_tokens}")
        bad = [t for t in prompt if not 0 <= t < self.vocab_size]
        if bad:
            raise ValueError(f"token ids outside [0, {self.vocab_size}): {bad[:5]}")
        if len(prompt) + max_new_tokens > self.max_len:
            raise ValueError(f"{len(prompt)} prompt + {max_new_tokens} new tokens exceed "
                             f"max_len {self.max_len}")
        # A request the pool or a step can never hold alone would wait forever (B5 §2).
        self.scheduler.check(len(prompt), max_new_tokens)
        with self._lock:
            if not self._open:
                raise RuntimeError("engine is not running")
            # One clock read: the Done event's t_submit equals the trace's, so a client stream can
            # be matched to its trace records exactly (B1-batch §2, B5 §4).
            t_ns = time.perf_counter_ns()
            request = BatchRequest(next(self._ids), list(prompt), max_new_tokens, ignore_eos,
                                   t_ns / 1e9, t_submit_ns=t_ns)
            # The worker gets its own copy of everything validated above: the caller may change
            # the returned request without bypassing the checks.
            self._unanswered[id(request)] = request
            self._queued += 1
            # t_ns travels with the copy: the metrics read the engine's submit time, never the
            # caller's mutable request.
            self._inbox.put((request, tuple(prompt), int(max_new_tokens), bool(ignore_eos), t_ns))
        return request

    def cancel(self, request: BatchRequest) -> None:
        """Stop a request whose caller has gone: it gets Done("cancelled") between two steps, and
        its seat and blocks go to the requests still waiting. Does nothing once it has ended."""
        with self._lock:
            # Queued behind the request's own submit, so the engine thread has always seen it.
            if self._open and id(request) in self._unanswered:
                self._inbox.put(_Control(lambda: self._cancel(request)))

    # Everything below runs on the engine thread only.

    def _cancel(self, request: BatchRequest) -> None:
        for seq in [*self.scheduler.running, *self.scheduler.waiting]:
            if seq.payload["request"] is request:
                self._finish(seq, "cancelled", None)
                self._gauges(len(self.scheduler.running))
                return

    def _record(self, event: str, t_ns: int | None = None, **fields) -> None:
        if self.trace is not None:
            self.trace.append({"ev": event, "t_ns": time.perf_counter_ns() if t_ns is None
                               else t_ns, **fields})

    def _answer(self, request: BatchRequest, done: Done) -> None:
        with self._lock:
            self._unanswered.pop(id(request), None)
        request.events.put(done)

    def _take(self, item) -> bool:
        """Handle one inbox item; False means stop."""
        if item is _STOP:
            return False
        if isinstance(item, _Control):
            item.run()
            return True
        request, prompt, max_new_tokens, ignore_eos, t_submit_ns = item
        with self._lock:
            self._queued -= 1
        seq = Sequence(arrival=next(self._arrivals), prompt_ids=list(prompt),
                       max_new_tokens=max_new_tokens, ignore_eos=ignore_eos,
                       payload={"request": request, "t_first": None, "t_last": None,
                                "t_submit": t_submit_ns / 1e9})
        self.scheduler.add(seq)
        self._record("arrive", req=request.id, arrival=seq.arrival,
                     t_submit_ns=request.t_submit_ns, t_submit=request.t_submit,
                     prompt_len=len(prompt), prompt=list(prompt))
        return True

    def _run(self) -> None:
        crash = None
        try:
            self._loop()
        except BaseException as e:  # noqa: BLE001 - a dead worker must still answer everyone
            crash = f"engine thread died: {type(e).__name__}: {e}"
            raise
        finally:
            # Close admission first, so no request is queued after the drain below.
            with self._lock:
                self._open = False
            self._cancel_all("error" if crash else "cancelled", crash)

    def _loop(self) -> None:
        running = True
        while running and not self._stopping.is_set():
            # Block only when idle; otherwise collect what arrived during the last step.
            if not self.scheduler.has_work():
                running = self._take(self._inbox.get())
            # Take at most what was queued now: producers that keep the inbox busy cannot hold
            # the running sequences' next step back.
            for _ in range(self._inbox.qsize()):
                if not running:
                    break
                try:
                    running = self._take(self._inbox.get_nowait())
                except queue.Empty:
                    break
            if not running or self._stopping.is_set() or not self.scheduler.has_work():
                continue
            self._step()

    def queue_depth(self) -> int:
        """Requests accepted but not running: the scheduler's waiting list plus the inbox."""
        with self._lock:
            queued = self._queued
        return len(self.scheduler.waiting) + queued

    def _step(self) -> None:
        try:
            self._one_step()
        finally:
            hook = self.on_step              # read once: a clear in between cannot call None
            if hook is not None:
                try:
                    hook(self)
                except Exception as e:  # noqa: BLE001 - a measurement hook must not stop serving
                    self.on_step_error, self.on_step = e, None

    def _one_step(self) -> None:
        # Named host ranges for B6 (4.5): a profiler attributes each GPU kernel to the range its
        # launch happened in. Without an active profiler a range costs a few microseconds.
        with record_function("bellows.schedule"):
            step = self.scheduler.schedule()
        step_no = self.stats["steps"]
        for victim in step.preempted:
            self.stats["preemptions"] += 1
            # t_ns is when it was preempted, inside schedule() (B5 §4), not when this is written.
            self._record("preempt", t_ns=step.preempted_ns[victim.arrival], step=step_no,
                         req=victim.payload["request"].id,
                         arrival=victim.arrival, streamed=len(victim.generated),
                         generated=list(victim.generated),
                         released=step.released[victim.arrival])
        self._record("decision", **step.snapshot, admitted=[s.arrival for s in step.prefill],
                     stop=step.admit_stop, budget_left=step.budget_left, at_stop=step.at_stop,
                     preempted=[s.arrival for s in step.preempted])
        batch = step.batch
        if not batch:
            # has_work() with nothing runnable means every running sequence was preempted in a
            # step, which schedule() rules out; fail loudly rather than spin.
            raise RuntimeError("scheduler returned an empty step with work pending")
        feeds = [s.to_feed() for s in batch]
        kinds = (["decode"] * len(step.decode)
                 + ["resume" if s.generated else "prefill" for s in step.prefill])
        self.stats["steps"] += 1
        self.stats["max_batch_seen"] = max(self.stats["max_batch_seen"], len(batch))
        self._gauges(len(batch))
        role = ("mixed" if step.decode and step.prefill
                else "decode" if step.decode else "prefill")
        try:
            inputs = []
            for s, f, k in zip(batch, feeds, kinds):
                # The copy of each request's ids to the device is that request's own work (B6).
                with role_range("decode" if k == "decode" else "prefill"):
                    inputs.append((torch.tensor(f, dtype=torch.long, device=self.device), s.cache))
            # Rows carry the ids fed, not only their count, so a resume is checked token for
            # token; free blocks are counted after this step's reservations (B1-batch §4). t_ns is
            # taken just before the forward is called: B5 §4's waiting interval ends there.
            self._record("forward", t_ns=time.perf_counter_ns(), step=step_no,
                         free_blocks=self.pool.allocator.num_free,
                         rows=[[s.arrival, k, len(f), list(f)]
                               for s, k, f in zip(batch, kinds, feeds)])
            with record_function(f"bellows.forward.{role}"):
                logits = self.model.forward_batch(inputs)
            if tuple(logits.shape) != (len(batch), self.vocab_size):
                raise RuntimeError(f"forward_batch returned logits of shape "
                                   f"{tuple(logits.shape)}, expected ({len(batch)}, "
                                   f"{self.vocab_size})")
            # argmax returns the first maximal index: ties to the lowest id (ADR-010). tolist()
            # waits for the GPU, so the host's wait for the forward shows up in this range.
            with record_function("bellows.sample"):
                tokens = logits.argmax(dim=-1).tolist()
        except Exception as e:
            # One forward serves every sequence in it, so a failure fails them all (E5 holds per
            # step, not per request); the engine keeps serving the rest.
            for s in batch:
                self._finish(s, "error", f"{type(e).__name__}: {e}")
            self._gauges(len(self.scheduler.running))
            return
        now = time.perf_counter()
        self._record("tokens", step=step_no,
                     out=[[s.arrival, t] for s, t in zip(batch, tokens)])
        # Histograms first, before any event leaves: a client that has its token (or Done) and
        # then scrapes /metrics finds that token counted.
        ttfts, gaps = [], []
        for s in batch:
            if s.payload["t_first"] is None:
                s.payload["t_first"] = now
                ttfts.append(now - s.payload["t_submit"])
            else:
                gaps.append(now - s.payload["t_last"])  # a preemption in between counts too
            s.payload["t_last"] = now
        self.metrics.observe_tokens(ttfts, gaps)
        for s, token in zip(batch, tokens):
            s.generated.append(token)
            s.payload["request"].events.put(Token(token))
            if token in self.eos_ids and not s.ignore_eos:
                self._finish(s, "eos", None)
            elif len(s.generated) == s.max_new_tokens:
                self._finish(s, "length", None)
        self._gauges(0 if not self.scheduler.has_work() else len(batch))

    def _gauges(self, batch_size: int) -> None:
        alloc = self.pool.allocator
        self.metrics.set_gauges(queue_depth=self.queue_depth(),
                                batch_size=batch_size,
                                used_blocks=alloc.num_blocks - alloc.num_free,
                                total_blocks=alloc.num_blocks)

    def _finish(self, seq: Sequence, reason: str, error: str | None) -> None:
        # Blocks go back before Done, so a client that sees Done sees a pool without them.
        self.scheduler.finish(seq)
        request = seq.payload["request"]
        self._record("finish", req=request.id, arrival=seq.arrival, reason=reason,
                     tokens=len(seq.generated), preemptions=seq.preemptions)
        self._answer(request, Done(reason, error, request.t_submit, seq.payload["t_first"],
                                   time.perf_counter()))

    def _cancel_all(self, reason: str, error: str | None) -> None:
        for seq in list(self.scheduler.running) + list(self.scheduler.waiting):
            try:
                self._finish(seq, reason, error)
            except Exception:  # noqa: BLE001 - after a crash the pool may be inconsistent
                request = seq.payload["request"]
                self._answer(request, Done(reason, error, request.t_submit,
                                           seq.payload["t_first"], time.perf_counter()))
        while True:  # admission is closed, so this drain sees every queued request
            try:
                item = self._inbox.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, _Control):
                item.done.set()  # not run: the engine is stopping; never leave a caller hanging
            elif item is not _STOP:
                request = item[0]
                self._answer(request, Done(reason, error, request.t_submit, None,
                                           time.perf_counter()))
        # Anything accepted but in no list: taken off the inbox when the worker died.
        with self._lock:
            lost = list(self._unanswered.values())
            self._queued = 0
        for request in lost:
            self._answer(request, Done(reason, error, request.t_submit, None,
                                       time.perf_counter()))
        try:   # a stopped engine reports idle; after a crash the pool may not be readable
            self._gauges(0)
        except Exception:  # noqa: BLE001
            pass
