# Phase 4 (4.8, 2026-12-07): GET /metrics.
"""HTTP front end: POST /generate streams token ids over SSE, POST /v1/completions answers in the
OpenAI completions format, GET /health (spec: docs/specs/server.md).

The server never runs the model. It hands each request to the engine thread (ADR-009) and waits
for that request's events in a worker thread, so the event loop stays free to answer /health
while a forward pass runs. When a client goes away its request is cancelled, so the engine does
not finish an answer nobody will read.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from typing import Literal, Protocol

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from bellows.engine import Done, Engine, Token

REPLACEMENT = "�"
DISCONNECT_POLL = 0.25   # seconds between checks that a client still waiting is still there


class TextCodec(Protocol):
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: Sequence[int]) -> str: ...


class GenerateBody(BaseModel):
    # Unknown fields are refused, sampling parameters included: Bellows is greedy only (ADR-010).
    model_config = ConfigDict(extra="forbid")

    prompt: str
    max_new_tokens: int = Field(ge=1)
    ignore_eos: bool = False


class CompletionBody(BaseModel):
    # The part of OpenAI's completions request that a greedy server can honour. The rest is
    # refused, not ignored, so a client never gets an answer it did not ask for.
    model_config = ConfigDict(extra="forbid")

    prompt: str
    model: str | None = None
    max_tokens: int = Field(default=16, ge=1)
    temperature: Literal[0] = 0
    n: Literal[1] = 1
    stream: bool = False


def sse(payload: dict) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode()


class TextStream:
    """Turns a growing list of ids into text pieces that never end inside a character.

    A byte-level BPE can split one character across tokens; decoding the first part alone gives
    U+FFFD. So each step decodes everything so far and holds back a trailing run of U+FFFD until
    a later token completes the character (or the stream ends).
    """

    def __init__(self, codec: TextCodec):
        self.codec, self.ids, self.sent = codec, [], ""

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        full = self.codec.decode(self.ids)
        if not full.startswith(self.sent):
            return ""  # earlier text changed under us: hold everything for the final event
        piece = full[len(self.sent):].rstrip(REPLACEMENT)
        self.sent += piece
        return piece

    def rest(self) -> str:
        full = self.codec.decode(self.ids)
        return full[len(self.sent):] if full.startswith(self.sent) else full


async def follow(engine: Engine, request, http: Request) -> AsyncIterator[Token | Done]:
    """The request's events up to Done; cancels it if the client leaves or the caller stops."""
    ended = False
    try:
        while not ended:
            # queue.get blocks, so it runs in a worker thread, never on the event loop (S4).
            waiting = asyncio.ensure_future(asyncio.to_thread(request.events.get))
            while not (await asyncio.wait({waiting}, timeout=DISCONNECT_POLL))[0]:
                if await http.is_disconnected():
                    return
            event = waiting.result()
            ended = isinstance(event, Done)
            if not ended and await http.is_disconnected():
                return
            yield event
    finally:
        # The Phase 1 baseline engine has no cancel; it finishes the answer as it always did.
        if not ended and hasattr(engine, "cancel"):
            engine.cancel(request)


def create_app(engine: Engine, tokenizer: TextCodec, *, model_name: str = "bellows",
               max_waiting: int | None = None) -> FastAPI:
    """`max_waiting`: refuse new requests with 429 while this many already wait (None: no limit)."""
    app = FastAPI()

    def submit(prompt: str, max_new_tokens: int, ignore_eos: bool):
        prompt_ids = list(tokenizer.encode(prompt))
        if not prompt_ids:
            raise HTTPException(422, "prompt encodes to no tokens")
        if max_waiting is not None and engine.queue_depth() >= max_waiting:
            raise HTTPException(429, "too many requests are waiting; try again soon",
                                headers={"Retry-After": "1"})
        try:
            return prompt_ids, engine.submit(prompt_ids, max_new_tokens, ignore_eos=ignore_eos)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        except RuntimeError as e:
            raise HTTPException(503, str(e)) from None

    @app.get("/health")
    def health():
        if engine.is_alive():
            return {"status": "ok"}
        return JSONResponse({"status": "unavailable"}, status_code=503)

    @app.get("/metrics")
    def metrics():
        # Only engines that keep metrics (the batch engine); the Phase 1 engine has none.
        source = getattr(engine, "metrics", None)
        if source is None:
            raise HTTPException(404, "this engine exposes no metrics")
        from bellows.metrics import CONTENT_TYPE
        return Response(source.render(), media_type=CONTENT_TYPE)

    @app.post("/generate")
    async def generate(body: GenerateBody, http: Request):
        prompt_ids, request = submit(body.prompt, body.max_new_tokens, body.ignore_eos)

        async def events():
            text = TextStream(tokenizer)
            async for event in follow(engine, request, http):
                if isinstance(event, Done):
                    yield sse({
                        "done": True, "reason": event.reason, "num_tokens": len(text.ids),
                        "text": text.rest(), "prompt_token_ids": prompt_ids,
                        "error": event.error,
                        "timing": {"t_submit": event.t_submit,
                                   "t_first_token": event.t_first_token,
                                   "t_done": event.t_done},
                    })
                    return
                yield sse({"token_id": event.token_id, "text": text.push(event.token_id)})

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/v1/models")
    def models():
        return {"object": "list",
                "data": [{"id": model_name, "object": "model", "owned_by": "bellows"}]}

    @app.post("/v1/completions")
    async def completions(body: CompletionBody, http: Request):
        prompt_ids, request = submit(body.prompt, body.max_tokens, False)
        head = {"id": f"cmpl-{uuid.uuid4().hex}", "object": "text_completion",
                "created": int(time.time()), "model": model_name}

        async def pieces():
            """(text, finish reason or None, tokens generated, error); the last has a reason."""
            text, count, held = TextStream(tokenizer), 0, None
            async for event in follow(engine, request, http):
                if isinstance(event, Done):
                    # Only an end token can still be held here if the model stopped: drop it.
                    piece = "" if held is None or event.reason == "eos" else text.push(held)
                    reason = "stop" if event.reason == "eos" else event.reason
                    yield piece + text.rest(), reason, count, event.error
                    return
                count += 1
                # One token late, because whether it was the end token is known only from Done.
                if held is not None and (piece := text.push(held)):
                    yield piece, None, count, None
                held = event.token_id

        def choice(text, reason):
            return {"index": 0, "text": text, "logprobs": None, "finish_reason": reason}

        if body.stream:
            async def chunks():
                async for text, reason, _, error in pieces():
                    if error is not None or reason == "cancelled":
                        yield sse({"error": {"message": error or "the server is stopping",
                                             "type": "server_error"}})
                        return
                    yield sse({**head, "choices": [choice(text, reason)]})
                yield b"data: [DONE]\n\n"

            return StreamingResponse(chunks(), media_type="text/event-stream")

        parts, reason, count, error = [], None, 0, None
        async for text, reason, count, error in pieces():
            parts.append(text)
        if reason not in ("stop", "length"):
            raise HTTPException(500, error or "the request was cancelled")
        return {**head, "choices": [choice("".join(parts), reason)],
                "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": count,
                          "total_tokens": len(prompt_ids) + count}}

    return app
