# Spec: `src/bellows/server.py` (Phase 1, owner: Hashith)

Contract, not design. Proposed 2026-12-05. Hashith may change any name before he
starts; the tests and `bench/prereg/1.4.md` change with it.

FastAPI app, served by uvicorn. It streams token ids over SSE because B1 compares ids, not text
(docs/prereg/B1.md). It never runs the model itself: it hands requests to the engine thread
(ADR-009) and waits for events without blocking the event loop.

## Interface (signatures only)

```python
def create_app(engine: Engine, tokenizer: TextCodec) -> fastapi.FastAPI: ...

class TextCodec(Protocol):
    def encode(self, text: str) -> list[int]: ...    # raw text, no special tokens, no template
    def decode(self, ids: Sequence[int]) -> str: ...
```

The production entry point wraps `tokenizers.Tokenizer.from_file(<snapshot>/tokenizer.json)`
(`encode(text, add_special_tokens=False).ids`; `decode(ids, skip_special_tokens=False)`; both
defaults are `True` in tokenizers 0.23.3, so both must be passed). Keeping special tokens in the
text means every streamed id is accounted for in it, EOS included. That is the Rust tokenizer
library, not transformers, so ADR-007 holds. Tests inject a byte-level fake.

## HTTP contract

`POST /generate`, JSON body:

| Field | Type | Rule |
|---|---|---|
| `prompt` | string | required, non-empty after encoding |
| `max_new_tokens` | int | required, ≥ 1 |
| `ignore_eos` | bool | optional, default `false` |

Any other field, including `temperature`, `top_p`, `top_k` and `seed`, is rejected with **422**
(greedy only, ADR-010). A schema error is **422**. A prompt that, with `max_new_tokens`, does not
fit the engine's `max_len` is **400**. No rejected request starts a stream; the error is a JSON body.

A valid request gets **200** with `content-type: text/event-stream`. Every event is one
`data: <json>` line followed by a blank line:
- one **token event** per generated token, in order: `{"token_id": int, "text": str}`;
- then exactly one **final event**: `{"done": true, "reason": "eos"|"length"|"error"|"cancelled",
  "num_tokens": int, "text": str, "prompt_token_ids": [int], "error": str|null, "timing":
  {"t_submit": float, "t_first_token": float|null, "t_done": float}}`, and the stream closes.
  Its `text` is whatever was still held back (see the text rule), usually `""`.

`prompt_token_ids` lets B1 check that the server tokenised the prompt exactly as the harness did
(B1.md §2). `timing` holds engine diagnostics; the client measures TTFT itself (1.4).

A client that disconnects has its request cancelled, running or waiting (batch engine only; the
Phase 1 engine finishes the answer). With `max_waiting` set, a request that arrives while that many
already wait gets **429** with `Retry-After: 1`. Requests that arrived during the current step count
as waiting.

`POST /v1/completions` (added 2026-12-22), JSON body: `prompt` (required), `max_tokens` (default
16), `stream` (default `false`), `model` (accepted, not checked), and `temperature` 0 and `n` 1 only.
Any other field or value is **422**. The answer is an OpenAI `text_completion`; streamed, each event
is one chunk and the last line is `data: [DONE]`. `finish_reason` is `stop` or `length`. Unlike
`/generate`, the EOS token is not part of the text. `GET /v1/models` lists the one served model.

`GET /health`: **200** `{"status": "ok"}` while the engine thread is alive, **503** otherwise.

## The text rule

The concatenation of every token event's `text`, then the final event's `text`, equals
`decode(all generated ids)`. No token event's `text` contains U+FFFD unless that full decode does
at that point. Why: a byte-level BPE splits rare characters across
tokens. With the pinned tokenizer (checked 2026-12-05), `𝔘` is ids `[124026, 246]`:
`decode([124026])` is `"�"` and `decode([124026, 246])` is `"𝔘"`. Sending the new suffix of
each running decode would stream `"�"` and then nothing. Text must be held back while the
decode ends in an incomplete character. If the stream ends inside one (the length limit can cut a
character in half), the remainder, U+FFFD included, goes in the final event's `text`.

## Invariants and the tests that hold them (`tests/contract/test_server.py`)

| # | Invariant | Test |
|---|---|---|
| S1 | Over real HTTP, token ids equal the oracle's greedy ids, then one final event (`length`, `num_tokens`) | `test_s1_stream_matches_oracle` |
| S2 | The text rule, on a scripted sequence that splits multi-byte characters, and on one cut mid-character | `test_s2_text_rule`, `test_s2_cut_mid_character` |
| S3 | Unknown fields and sampling parameters → 422; bad values → 422; too long → 400; no stream started | `test_s3_rejections` |
| S4 | `/health` answers while a stream is held mid-generation by the engine (the event loop is free) | `test_s4_health_while_streaming` |
| S5 | EOS: the EOS token is the last token event, reason `eos`; with `ignore_eos`, all tokens, reason `length` | `test_s5_eos` |
| S6 | `prompt_token_ids` equals `tokenizer.encode(prompt)` | `test_s1_stream_matches_oracle` |
| S7 | An engine error mid-stream ends that stream with a final event `reason="error"`; the next request works | `test_s7_error_mid_stream` |
| S8 | `/health` is 503 once the engine has stopped | `test_s8_health_after_stop` |
| D1–D3 | A client that leaves frees its seat, blocks or place in line; the other streams keep their exact tokens | `test_completions.py`, `test_d1`–`test_d3` |
| Q1 | A full waiting line answers 429 | `test_completions.py`, `test_q1` |
| O1–O4 | `/v1/completions` gives the oracle's text, streamed or not, hides EOS and refuses what it cannot do | `test_completions.py`, `test_o1`–`test_o4` |

## How the tests run

A real uvicorn server on `127.0.0.1` and a free port, in a background thread, with an httpx client.
In-process ASGI transports buffer whole responses and would hide streaming bugs: httpx 0.29.0's
`ASGITransport` collects every body part before it returns (`httpx/_transports/asgi.py:128-187`,
read 2026-12-05). So the tests do not use them. The tests skip until `bellows.server`,
`bellows.engine` and `bellows.model.qwen3` exist, and until `fastapi`, `uvicorn` and `httpx` are
installed.

Dependency trap, found 2026-12-05: fastapi 0.165.1 with opentelemetry-api 1.46.0 answers every
request with 500 (`TypeError: get_logger() takes 1 positional argument…`). opentelemetry 1.46.0
moved `ProxyLoggerProvider` to `opentelemetry.logs._internal` and made `get_logger`'s arguments
keyword-only. FastAPI's "is telemetry configured" check (`fastapi/telemetry/_api.py:267-280`) still
names the old module, so it turns logging on, then calls `get_logger` positionally
(`fastapi/telemetry/_asgi.py:332-336`). opentelemetry-api 1.45.3 works. The lock must pin a pair
that works; S1 fails at once if it does not.
