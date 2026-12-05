"""Fixed-length Bellows SSE requests with client-side timestamps."""

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
import gc
import json
import math
import random
import time

import httpx


@dataclass(frozen=True)
class Workload:
    prompt: str
    prompt_token_ids: tuple[int, ...]
    output_tokens: int
    timeout_s: float = 5


@dataclass(frozen=True)
class Sample:
    request_id: int
    scheduled_ns: int | None
    send_ns: int
    token_ns: tuple[int, ...]
    done_ns: int

    def record(self):
        intervals = [(end - start) / 1_000_000 for start, end in zip(self.token_ns, self.token_ns[1:])]
        metrics = {"ttft_ms": (self.token_ns[0] - self.send_ns) / 1_000_000}
        if intervals:
            metrics["itl_ms"] = intervals
        if self.scheduled_ns is not None:
            metrics["send_lag_ms"] = (self.send_ns - self.scheduled_ns) / 1_000_000
        return {
            "request_id": self.request_id,
            "scheduled_ns": self.scheduled_ns,
            "send_ns": self.send_ns,
            "token_ns": self.token_ns,
            "done_ns": self.done_ns,
            "warmup": False,
            "metrics": metrics,
        }


async def events(response: httpx.Response):
    pending = b""
    data = None
    async for chunk in response.aiter_bytes():
        received_ns = time.perf_counter_ns()
        pending += chunk
        while b"\n" in pending:
            line, _, pending = pending.partition(b"\n")
            line = line.removesuffix(b"\r")
            if not line:
                if data is not None:
                    yield json.loads(data.decode("utf-8")), received_ns
                    data = None
            elif not line.startswith(b":"):
                if not line.startswith(b"data:") or data is not None:
                    raise ValueError("expected one SSE data line per event")
                data = line.removeprefix(b"data:")
    if pending or data is not None:
        raise ValueError("SSE ended before a frame was complete")


def validate_final(event, workload, token_count):
    ids = event.get("prompt_token_ids")
    if (
        event.get("done") is not True
        or event.get("reason") != "length"
        or event.get("error", False) is not None
        or not isinstance(event.get("text"), str)
        or not isinstance(event.get("timing"), dict)
        or type(event.get("num_tokens")) is not int
        or event["num_tokens"] != token_count
        or token_count != workload.output_tokens
        or not isinstance(ids, list)
        or any(type(token_id) is not int for token_id in ids)
        or tuple(ids) != workload.prompt_token_ids
    ):
        raise ValueError("invalid SSE terminal event for fixed-length workload")


async def request(client: httpx.AsyncClient, workload: Workload, request_id, scheduled_ns=None):
    if workload.output_tokens < 1 or not math.isfinite(workload.timeout_s) or workload.timeout_s <= 0:
        raise ValueError("expected positive output token count and a finite positive timeout")
    payload = {"prompt": workload.prompt, "max_new_tokens": workload.output_tokens, "ignore_eos": True}
    token_ns = []
    terminal = False
    async with asyncio.timeout(workload.timeout_s):
        send_ns = time.perf_counter_ns()
        async with client.stream("POST", "/generate", json=payload) as response:
            media_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if response.status_code != 200 or media_type != "text/event-stream":
                raise ValueError(f"expected HTTP 200 SSE, got {response.status_code} {media_type!r}")
            async for event, received_ns in events(response):
                if terminal or not isinstance(event, dict):
                    raise ValueError("unexpected SSE event")
                if "done" in event:
                    validate_final(event, workload, len(token_ns))
                    terminal = True
                    continue
                token_id = event.get("token_id")
                if type(token_id) is not int or token_id < 0 or not isinstance(event.get("text"), str):
                    raise ValueError("invalid SSE token event")
                if len(token_ns) == workload.output_tokens:
                    raise ValueError("too many SSE token events")
                token_ns.append(received_ns)
    if not terminal:
        raise ValueError("missing SSE terminal event")
    return Sample(request_id, scheduled_ns, send_ns, tuple(token_ns), time.perf_counter_ns())


@contextmanager
def frozen_heap():
    """Move every object that exists before the run out of the collector's reach.

    A full collection scans every tracked object. In a process that has imported torch and
    transformers that took 84 ms on 2026-12-05, inside a timed request, and was read as server
    latency. Frozen objects are never scanned, so a collection during the run only walks what
    the run allocated.
    """
    gc.collect()
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()


async def closed_loop(client: httpx.AsyncClient, workload: Workload, *, count, concurrency):
    """Send one request at a time in each worker."""
    if not 1 <= concurrency <= count:
        raise ValueError("expected 1 <= concurrency <= count")

    async def worker(index):
        return [await request(client, workload, i) for i in range(index, count, concurrency)]

    with frozen_heap():
        async with asyncio.TaskGroup() as group:
            workers = [group.create_task(worker(i)) for i in range(concurrency)]
    return sorted((sample for task in workers for sample in task.result()), key=lambda sample: sample.request_id)


async def poisson(client: httpx.AsyncClient, workload: Workload, *, count, rate, seed):
    """Issue a finite Poisson schedule. Size the client's pool for the offered load."""
    if count < 1 or not math.isfinite(rate) or rate <= 0:
        raise ValueError("expected a positive request count and a finite positive arrival rate")

    async def arrival(index, scheduled_ns):
        wait_s = (scheduled_ns - time.perf_counter_ns()) / 1_000_000_000
        if wait_s > 0:
            await asyncio.sleep(wait_s)
        return await request(client, workload, index, scheduled_ns)

    rng = random.Random(seed)
    with frozen_heap():
        epoch_ns = time.perf_counter_ns()
        offset_s = 0.0
        async with asyncio.TaskGroup() as group:
            tasks = []
            for index in range(count):
                tasks.append(group.create_task(arrival(index, epoch_ns + round(offset_s * 1_000_000_000))))
                offset_s += rng.expovariate(rate)
    return [task.result() for task in tasks]
