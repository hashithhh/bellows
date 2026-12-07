# Phase 4 (4.8, 2026-12-07): GET /metrics.
"""HTTP front end: POST /generate streams token ids over SSE, GET /health (spec:
docs/specs/server.md).

The server never runs the model. It hands each request to the engine thread (ADR-009) and waits
for that request's events in a worker thread, so the event loop stays free to answer /health
while a forward pass runs.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from typing import Protocol

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from bellows.engine import Done, Engine

REPLACEMENT = "�"


class TextCodec(Protocol):
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: Sequence[int]) -> str: ...


class GenerateBody(BaseModel):
    # Unknown fields are refused, sampling parameters included: Bellows is greedy only (ADR-010).
    model_config = ConfigDict(extra="forbid")

    prompt: str
    max_new_tokens: int = Field(ge=1)
    ignore_eos: bool = False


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


def create_app(engine: Engine, tokenizer: TextCodec) -> FastAPI:
    app = FastAPI()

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
    async def generate(body: GenerateBody):
        prompt_ids = list(tokenizer.encode(body.prompt))
        if not prompt_ids:
            raise HTTPException(422, "prompt encodes to no tokens")
        try:
            request = engine.submit(prompt_ids, body.max_new_tokens, ignore_eos=body.ignore_eos)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        except RuntimeError as e:
            raise HTTPException(503, str(e)) from None

        async def events():
            text = TextStream(tokenizer)
            while True:
                # queue.get blocks, so it runs in a worker thread, never on the event loop (S4).
                event = await asyncio.to_thread(request.events.get)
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

    return app
