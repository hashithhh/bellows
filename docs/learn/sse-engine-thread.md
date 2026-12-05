# The server, the engine thread and server-sent events

An explainer for steps 1.3 and 1.4 (`engine.py` and `server.py`, ADR-009). It explains mechanisms
and contains no code for any Bellows module. Each claim has a source tag in brackets, and the tags
are defined at the end. Written on 2026-12-05.

## The problem: a forward pass blocks the event loop
An asyncio event loop runs in one thread and runs every callback and Task in that thread. While
one Task runs, no other Task in that thread can. A Task can give up the thread only at an `await`
[py-dev], and not every `await` gives it up: awaiting a future that is already done returns its
result at once, without yielding [cpy-fut:286-292; m]. Only an `await` on something not yet done
lets other Tasks run. Blocking, CPU-bound code called directly delays every other Task and all I/O for as long
as it runs [py-dev].

A forward pass of the model is that kind of call. ADR-009 says so: "a forward pass blocks the
event loop" [adr]. If the HTTP handler ran the model itself, `/health` and every other open stream
would wait until it finished.

## ADR-009: one thread owns the GPU and the cache
ADR-009: one thread owns the GPU and the KV pool, the async server talks to it through queues, and
"one owner means no locks" [adr].

The standard library can also run a blocking function on another thread: `asyncio.to_thread`, or
`loop.run_in_executor` with a thread pool [py-task; py-dev]. The docs add a caveat. Because of the
GIL, `to_thread` is usually only useful for I/O-bound functions, unless the extension releases the
GIL [py-task]. Whether PyTorch releases the GIL inside its operators is **not verified** in this
session. So Bellows tests the property directly rather than assuming it: S4 requires `/health` to
answer while the engine holds a stream mid-generation [spec-srv S4].

Why one long-lived thread rather than a thread per request? Threads per request would run forward
passes side by side on the same GPU. Once requests share a KV pool (later phases), every access to
the pool would need a lock. A single owner serialises the work by construction [adr]. Phase 1
serves one request at a time anyway [spec-eng].

## Crossing from the engine thread to the event loop
The engine thread produces events, and the HTTP handler consumes them inside the event loop. Two
rules from the Python docs govern that crossing [py-dev]:
- "Almost all asyncio objects are not thread safe."
- Code on another OS thread must schedule work onto the loop with `loop.call_soon_threadsafe` (for
  a callback) or `asyncio.run_coroutine_threadsafe` (for a coroutine).

The engine contract delivers each request's events on its own `.events` queue: `Token` events, then
one `Done` [spec-eng]. How the server waits on that queue without blocking the loop is the owner's
design. In the validation of the tests on branch `cc/1.3`, a server that blocked the loop while
waiting for the next event failed S4.

## Server-sent events: the format on the wire
The WHATWG HTML Standard defines the general `text/event-stream` format [whatwg §9.2.5-9.2.6]:
- The stream is a sequence of lines.
- A line that starts with a colon is a comment and is ignored.
- A line with a colon is `field: value`, with one space after the colon removed. A non-empty line
  with no colon is a field whose name is the whole line and whose value is empty.
- For the field `data`, the value is appended to the event's data buffer, followed by a newline,
  so one event may span several `data` lines.
- A **blank line dispatches** the event. If the stream ends before that blank line, the incomplete
  event is discarded, not dispatched.

That is the general grammar. Bellows' server contract is narrower (below): exactly one `data`
line per event, and no other fields. *(Corrected 2026-12-05 after review, which found the
no-colon and end-of-stream rules missing.)*

Some legacy proxy servers drop idle HTTP connections. To prevent that, authors can send a comment
line every 15 seconds or so [whatwg §9.2.7].

Bellows' server contract sends each event as one `data: <json>` line followed by a blank line:
token events first, then exactly one final event [spec-srv]. The token ids travel inside the JSON
because B1 compares ids, not text [spec-srv]. The test client skips blank lines and comment lines
(`tests/contract/test_server.py:63` on `main`), so keep-alive comments do not break it. The B1
harness accepts them too, but it rejects anything else the general grammar allows and the contract
does not: a second `data` line in one event, other fields, or a last event with no blank line.

## Why the streaming tests run a real server
httpx's in-process ASGI transport collects every body part before it returns a response. It
gathers them into a list and builds the response only after the app has finished
[httpx:128-130, 176-187]. A test through that transport would see a buffered stream as a perfect
one. So the server tests run a real uvicorn on loopback [spec-srv].

## Why the server holds text back
Qwen3's tokenizer is a byte-level BPE [q3 §2], so one character can be split across tokens. With
the pinned tokenizer, `𝔘` is ids `[124026, 246]`. Decoding the first id alone gives U+FFFD (`�`),
and decoding both gives `𝔘` [m]. A server that sent the decode of each new token would stream `�`
followed by nothing. The contract therefore holds text back while the running decode ends in an
incomplete character. Whatever is left when the stream ends goes in the final event [spec-srv].

## Sources (all opened 2026-12-05)
- **[py-dev]** Python 3.12 documentation, "Developing with asyncio": *Concurrency and
  Multithreading* and *Running Blocking Code*.
- **[py-task]** Python 3.12 documentation, "Coroutines and Tasks": *Running in Threads*
  (`asyncio.to_thread`, including the GIL note).
- **[whatwg]** WHATWG HTML Living Standard, §9.2 Server-sent events: 9.2.5 *Parsing an event
  stream*, 9.2.6 *Interpreting an event stream*, 9.2.7 *Authoring notes*.
- **[adr]** Vault note "Bellows - Decisions": ADR-009.
- **[spec-srv]** `docs/specs/server.md` at `6044c0f`, on `main` since merge `385dcfc`: the HTTP
  contract, the text rule, S4 and "How the tests run".
- **[spec-eng]** `docs/specs/engine.md` at the same commit: the interface and the Phase 1 scope.
- **[httpx:N]** httpx 0.29.0, tag commit `c894c553dbbc6ecc25843d9ea8159a1e826f01d3`,
  `httpx/_transports/asgi.py`, line N. The installed copy is byte-identical to the tag (`cmp`).
- **[cpy-fut:N]** CPython 3.12.16, `Lib/asyncio/futures.py`, line N (`Future.__await__`, the
  pure-Python implementation). Opened in the installed interpreter. CPython normally uses the C
  `_asyncio.Future`; the [m] probe below ran on that default.
- **[q3]** Qwen Team, *Qwen3 Technical Report*, arXiv:2505.09388v1, §2 (tokenizer).
- **[m]** Measured on 2026-12-05 with tokenizers 0.23.3 on the pinned `tokenizer.json` (Qwen/Qwen3-0.6B
  at `c1899de289a04d12100db370d81485cdf75e47ca`), with `add_special_tokens=False` and
  `skip_special_tokens=False`. Also, on Python 3.12.16: a Task that awaits an already-done future
  continues before a Task scheduled earlier gets to run; `await asyncio.sleep(0)` lets it run.

## Self-check
1. A handler awaits nothing while it runs a 200 ms forward pass. What happens to a `/health`
   request that arrives 10 ms later, and why?
2. ADR-009 gives one thread the GPU and the cache. What problem would one thread per request create
   once requests share a KV pool?
3. The engine thread has a token ready. Which rule from the asyncio docs limits how it may hand
   that token to the event loop?
4. Which SSE lines does a client ignore? Which line ends an event? Why might a server send a line
   that the client ignores?
5. Why can't the server simply send `decode([new_id])` as the text of each token event?
