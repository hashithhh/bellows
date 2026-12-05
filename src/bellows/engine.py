"""The engine thread: owns the model and the KV cache, serves one request at a time (Phase 1).

Spec: docs/specs/engine.md. ADR-009: only this thread touches the model, so a forward pass never
blocks the server's event loop and the cache needs no lock. Callers talk to it through queues:
`submit` puts a Request on the inbox, and the engine pushes Token events, then one Done, onto
that request's own queue.
"""

from __future__ import annotations

import itertools
import queue
import threading
import time
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

import torch

from bellows.kv.block_table import PagedKVCache
from bellows.kv.prefix_cache import PrefixCache

_STOP = object()  # wakes the engine thread when it is waiting on an empty inbox


class _Control:
    """A function the engine thread runs between requests; `done` is set after it ran."""

    def __init__(self, fn):
        self.fn = fn
        self.done = threading.Event()

    def run(self) -> None:
        try:
            self.fn()
        finally:
            self.done.set()


@dataclass(frozen=True)
class Token:
    token_id: int


@dataclass(frozen=True)
class Done:
    reason: str  # "eos" | "length" | "error" | "cancelled"
    error: str | None
    t_submit: float
    t_first_token: float | None
    t_done: float


@dataclass
class Request:
    id: int
    prompt_ids: list[int]
    max_new_tokens: int
    ignore_eos: bool
    t_submit: float
    events: queue.Queue = field(default_factory=queue.Queue)


class Engine:
    def __init__(self, model, *, max_len: int, eos_ids: Collection[int], kv_pool=None,
                 prefix_cache: bool = False):
        self.model = model
        # With a pool (Phase 2) each request's KV lives in pool blocks; without one the Phase 1
        # contiguous cache is used, which keeps the sequential baseline runnable.
        self.kv_pool = kv_pool
        if prefix_cache and kv_pool is None:
            raise ValueError("prefix_cache needs a kv_pool")
        # Owned by the engine thread like the pool; others only read the counters.
        self.prefix = PrefixCache(kv_pool.allocator, kv_pool.block_size) if prefix_cache else None
        self.stats = {"prefix_hit_blocks": 0, "prefix_hits_per_request": [],
                      "prefix_evictions_per_request": []}
        self.max_len = max_len
        self.eos_ids = frozenset(int(i) for i in eos_ids)
        self.vocab_size = model.config.vocab_size
        self.device = next(model.parameters()).device
        self._inbox: queue.Queue = queue.Queue()
        self._ids = itertools.count()
        self._thread: threading.Thread | None = None
        self._stopping = threading.Event()
        # Guards the open/closed state together with the put onto the inbox, so no request can
        # land on the inbox after the engine thread has drained it for the last time.
        self._lock = threading.Lock()
        self._open = False

    def start(self) -> None:
        with self._lock:
            if self._thread is not None:
                raise RuntimeError("engine already started")
            self._thread = threading.Thread(target=self._run, name="bellows-engine", daemon=True)
            self._open = True
            self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        with self._lock:
            self._open = False
        self._stopping.set()
        self._inbox.put(_STOP)
        if self._thread is not None:
            self._thread.join(timeout)

    def clear_prefix_cache(self, timeout: float = 30.0) -> None:
        """Evict every unreferenced cached block, on the engine thread (ADR-009: the cache has no
        lock, so only that thread may touch it). Returns once done; B9 calls it between pairs."""
        if self.prefix is None:
            return
        control = _Control(self.prefix.clear)
        with self._lock:
            if not self._open:
                raise RuntimeError("engine is not running")
            self._inbox.put(control)
        if not control.done.wait(timeout):
            raise TimeoutError("engine did not clear the prefix cache in time")

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def submit(self, prompt_ids: Sequence[int], max_new_tokens: int, *,
               ignore_eos: bool = False) -> Request:
        prompt = [int(t) for t in prompt_ids]
        # Validate here, on the caller's thread, so a bad request never reaches the engine (F1).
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
        with self._lock:
            if not self._open:
                raise RuntimeError("engine is not running")
            request = Request(next(self._ids), prompt, max_new_tokens, ignore_eos,
                              time.perf_counter())
            self._inbox.put(request)
        return request

    # Everything below runs on the engine thread only.

    def _run(self) -> None:
        while not self._stopping.is_set():
            request = self._inbox.get()
            if request is _STOP:
                break
            if isinstance(request, _Control):
                request.run()
                continue
            self._serve(request)
        while True:  # stop() closed the inbox first, so this drain sees every queued request
            try:
                request = self._inbox.get_nowait()
            except queue.Empty:
                return
            if isinstance(request, _Control):
                request.done.set()  # not run: the engine is stopping; never leave a caller hanging
            elif request is not _STOP:
                self._finish(request, "cancelled", None, None)

    def _serve(self, request: Request) -> None:
        timing = {"t_first": None, "tokens": []}
        cache = None
        evicted_before = self.prefix.evictions if self.prefix is not None else 0
        try:
            # A fresh cache per request, sized for this request only (E6).
            size = len(request.prompt_ids) + request.max_new_tokens
            cache = (self.model.new_cache(size) if self.kv_pool is None
                     else PagedKVCache(self.kv_pool, size, prefix=self.prefix))
            if self.prefix is not None:
                reused = self.prefix.match(request.prompt_ids)
                cache.adopt(reused)
                self.stats["prefix_hit_blocks"] += len(reused)
                self.stats["prefix_hits_per_request"].append(len(reused))
            elif self.kv_pool is not None:
                self.stats["prefix_hits_per_request"].append(0)
            reason, error = self._decode(request, cache, timing), None
        except Exception as e:  # one request's failure must not take the engine down (E5)
            reason, error = "error", f"{type(e).__name__}: {e}"
        # Give the blocks back before Done goes out, so a client that sees Done also sees a pool
        # without this request in it; on every exit path, or the pool leaks a request each time.
        if isinstance(cache, PagedKVCache):
            if self.prefix is not None and reason != "error":
                # Tokens whose KV the cache holds: the prompt, then every generated token but the
                # last one, which was never fed back. The engine keeps them in `timing`.
                held = (list(request.prompt_ids) + timing["tokens"])[:len(cache)]
                self.prefix.register(cache.block_ids, held)
            cache.release()
        if self.prefix is not None:  # 2.3: cached blocks this request's allocations evicted
            self.stats["prefix_evictions_per_request"].append(self.prefix.evictions
                                                              - evicted_before)
        self._finish(request, reason, error, timing["t_first"])

    def _decode(self, request: Request, cache, timing: dict) -> str:
        """Run the request to its end; push its Tokens and return the Done reason."""
        # With a prefix hit the cache already holds the reused blocks' tokens: feed only the rest.
        next_input = request.prompt_ids[len(cache):]
        for n in range(1, request.max_new_tokens + 1):
            if self._stopping.is_set():
                return "cancelled"
            ids = torch.tensor(next_input, dtype=torch.long, device=self.device)
            # argmax returns the first maximal index: ties go to the lowest id, as in the
            # reference (ADR-010).
            token = int(torch.argmax(self.model(ids, cache)[-1]))
            if timing["t_first"] is None:
                timing["t_first"] = time.perf_counter()
            request.events.put(Token(token))
            timing["tokens"].append(token)
            if token in self.eos_ids and not request.ignore_eos:
                return "eos"
            if n == request.max_new_tokens:
                break
            next_input = [token]
        return "length"

    @staticmethod
    def _finish(request: Request, reason: str, error: str | None, t_first: float | None) -> None:
        request.events.put(Done(reason, error, request.t_submit, t_first, time.perf_counter()))
