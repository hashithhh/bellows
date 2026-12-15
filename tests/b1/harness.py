"""B1 harness: judge an engine's HTTP token stream against reference.py and the transformers oracle.

Implements the procedure in docs/prereg/B1.md: three comparisons (§3: E by R, E by O, R by O),
each prefix-conditioned (§4), in the strict tier or the bf16 tier with an ε (§5), plus the length
and EOS checks (§8). It returns a JSON-ready record holding the B1 fields of §9. The environment
block and the file writing belong to the result writer (X1).

The harness loads no model and starts no server. The caller passes a running server's URL, a
tokenizer's `encode`, and the judges. So the same code serves the CPU test
(tests/b1/test_b1_cpu.py, tiny model) and the GPU run (the benchmark lane, under the GPU lock).

A judge is a function `(prompt_ids, continuation) -> list[Step]`: step i is scored on
`prompt_ids + continuation[:i]`, the candidate's own prefix. `reference_judge` wraps
`reference.score`; `logits_judge(oracle_last_logits(hf_model))` is the oracle.

In the bf16 tier, ε is never taken on its own: the run passes the calibration result as
`load_calibration` reads it from its Git commit, and the verdict is invalid unless that result is
a valid attempt whose ε is the run's ε (B1.md §6 item 11, on cc/1.0-b1-prereg).
"""

import asyncio
import base64
import hashlib
import json
import math
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from decimal import ROUND_FLOOR, Decimal, localcontext

TOP_K = 5
COMPARISONS = ("e_by_r", "e_by_o", "r_by_o")
PARTIES = ("E", "R", "O")

# docs/specs/server.md, "HTTP contract": the exact event schema.
TOKEN_KEYS = {"token_id", "text"}
FINAL_KEYS = {"done", "reason", "num_tokens", "text", "prompt_token_ids", "error", "timing"}
TIMING_KEYS = {"t_submit", "t_first_token", "t_done"}
REASONS = {"eos", "length", "error", "cancelled"}

# docs/prereg/B1.md §5, arithmetic policy (D7): pinned torch 2.15 settings, and exactly one SDPA
# backend enabled (math for every fp32 party).
PINNED = {
    "allow_tf32": False,
    "fp32_precision": "none",
    "float32_matmul_precision": "highest",
    "allow_bf16_reduced_precision_reduction": True,
    "fp16_bf16_reduction_math_sdp": False,
}
SDP_BACKENDS = ("flash", "mem_efficient", "math", "cudnn", "overrideable")
FP32_BACKEND = "math"
RECORDED_ONLY = ("cudnn_allow_tf32", "deterministic_algorithms")  # booleans, required as evidence
# D7's environment table: any variable with these prefixes must be absent at launch, except the
# one allowed name. Each party's entry point records them before `import torch`.
ENV_PREFIXES = ("TORCH_", "PYTORCH_", "CUDA_", "CUBLAS", "CUDNN_", "NVIDIA_")
ENV_ALLOWED = {"CUDA_VISIBLE_DEVICES"}

# B1.md §6 item 10: one calibration attempt holds 16 prompts x 128 steps x 4 pairs x 3 batch
# sizes x 2 runs δ values.
CALIBRATION_N = 16 * 128 * 4 * 3 * 2
BF16_PROCESS = "bf16"  # the calibration process that ran the bf16 candidates
# A whole 128-token response is under 100 KB; a body this large is a runaway, not a stream.
MAX_BODY_BYTES = 16 << 20


class Malformed(Exception):
    """The stream broke the server contract (docs/specs/server.md). It fails B1 for that prompt.

    `raw` holds the lines parsed so far; `wire` every byte of the response body received, so a
    partial line is kept too (B1.md §3).
    """

    def __init__(self, reason, raw, wire=b""):
        super().__init__(reason)
        self.reason, self.raw, self.wire = reason, list(raw), bytes(wire)

    def record(self):
        """JSON-ready: the wire bytes as base64 (lossless) and as text (readable)."""
        return {
            "reason": self.reason,
            "raw": self.raw,
            "wire": base64.b64encode(self.wire).decode(),
            "wire_text": self.wire.decode("utf-8", errors="replace"),
        }


@dataclass(frozen=True)
class Step:
    """One judged step: the candidate's token and the judge's view of the same prefix."""

    token: int
    token_logit: float
    top_ids: tuple
    top_logits: tuple
    finite: bool


def rank(logits, top_k=TOP_K):
    """(top_ids, top_logits, all_finite, values) with ties to the lowest id.

    Takes a 1-D tensor or a list. The finiteness check is separate because a NaN sorts first.
    """
    if hasattr(logits, "detach"):
        import torch

        x = logits.detach().float().cpu()
        values, ids = torch.sort(x, descending=True, stable=True)
        finite = bool(torch.isfinite(x).all())
        return tuple(ids[:top_k].tolist()), tuple(values[:top_k].tolist()), finite, x.tolist()
    xs = [float(v) for v in logits]
    order = sorted(range(len(xs)), key=lambda j: (-xs[j], j))[:top_k]
    finite = all(math.isfinite(v) for v in xs)
    return tuple(order), tuple(xs[j] for j in order), finite, xs


def logits_judge(last_logits, top_k=TOP_K):
    """A judge from `last_logits(prefix_ids) -> 1-D logits`: one full forward per step.

    The candidate's tokens are checked before any judge sees them (`read_events` for E,
    `token_problems` for R), so a token that is not an id here is a harness bug.
    """

    def score(prompt_ids, continuation):
        steps = []
        for i, token in enumerate(continuation):
            prefix = list(prompt_ids) + list(continuation[:i])
            top_ids, top_logits, finite, xs = rank(last_logits(prefix), top_k)
            if not is_int(token) or not 0 <= token < len(xs):
                raise ValueError(f"step {i}: {token!r} is not a token id in [0, {len(xs)})")
            steps.append(Step(token, float(xs[token]), top_ids, top_logits, finite))
        return steps

    return score


def oracle_last_logits(hf_model):
    """O (B1.md §3): transformers fp32, eager attention, no cache, forward only. Refuses others."""
    import torch

    impl = getattr(hf_model.config, "_attn_implementation", None)
    dtypes = {p.dtype for p in hf_model.parameters()}
    if impl != "eager" or dtypes != {torch.float32}:
        raise ValueError(f"the oracle must be fp32 with eager attention, got {impl} and {dtypes}")
    device = next(hf_model.parameters()).device

    def last_logits(prefix):
        with torch.no_grad():
            out = hf_model(input_ids=torch.tensor([prefix], device=device), use_cache=False)
        return out.logits[0, -1]

    return last_logits


def crucible_last_logits(model):
    """O for Crucible (bench/prereg/B10.md §4): Crucible's own `Transformer` (the training code,
    tests/oracle/crucible_model.py), fp32, no cache, forward only. Refuses anything else."""
    import torch

    dtypes = {p.dtype for p in model.parameters()}
    if type(model).__name__ != "Transformer" or dtypes != {torch.float32}:
        raise ValueError(f"the Crucible oracle must be its fp32 Transformer, got "
                         f"{type(model).__name__} with {dtypes}")
    device = next(model.parameters()).device

    def last_logits(prefix):
        with torch.no_grad():
            return model(torch.tensor([prefix], device=device))[0, -1]

    return last_logits


def reference_judge(reference, model, top_k=TOP_K):
    """R through `reference.score` (docs/specs/reference.md).

    `score` returns only the top-k and the candidate's logit, so R reports whether the whole logit
    row was finite (`StepScore.all_finite`); a -inf at a low rank never reaches the top-k.
    Nothing is coerced: an id that is not an `int`, or a logit that is not a number, reaches
    `compare` as it is and makes the comparison malformed (docs/specs/reference.md types).
    """

    def score(prompt_ids, continuation):
        out = reference.score(model, list(prompt_ids), list(continuation), top_k=top_k)
        steps = []
        for s in out:
            top_ids, top_logits = as_tuple(s.top_ids), as_tuple(s.top_logits)
            values = (s.token_logit, *(top_logits if type(top_logits) is tuple else ()))
            finite = s.all_finite is True and all(is_number(v) and math.isfinite(v) for v in values)
            steps.append(Step(s.token, s.token_logit, top_ids, top_logits, finite))
        return steps

    return score


def as_tuple(x):
    """A list or tuple as a tuple; anything else unchanged, for `step_problem` to reject."""
    return tuple(x) if type(x) in (list, tuple) else x


def check_eps(eps):
    """ε is None (strict tier) or a finite number >= 0 (B1.md §6 item 9). Anything else is a bug
    in the caller, and an infinite ε would allow every divergence."""
    if eps is None:
        return
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps < 0:
        raise ValueError(f"epsilon must be None or a finite number >= 0, got {eps!r}")


def epsilon_from_max(max_delta):
    """B1.md §6 item 4: the smallest 2-significant-figure value whose float is strictly greater
    than max δ; 0 if max δ is 0. So the case that set the maximum satisfies `m_i < ε` in floats.

    Exact decimal arithmetic on the float's own value. The next 2-s.f. value above it can still
    be the same float: the double 0.3 lies just below 3/10, so 0.30 rounds back to it. Then the
    next candidate (0.31) is taken.
    """
    if max_delta == 0:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = 1000  # a float's exact decimal expansion has at most 767 significant digits
        d = Decimal(max_delta)
        unit = Decimal(1).scaleb(d.adjusted() - 1)  # one step in the 2nd significant figure
        steps = (d / unit).to_integral_value(rounding=ROUND_FLOOR) + 1
        while float(steps * unit) <= max_delta:
            steps += 1
        return float(steps * unit)


def _reject_constant(name):
    raise ValueError(f"{name} is not JSON")


def loads_strict(text):
    """`json.loads` without the NaN, Infinity and -Infinity that Python's decoder accepts."""
    return json.loads(text, parse_constant=_reject_constant)


def step_problem(s):
    """None if `s` has the types docs/specs/reference.md gives a StepScore, else the reason."""
    if not is_int(s.token):
        return f"token {s.token!r} is not an int"
    if not is_number(s.token_logit):
        return f"token_logit {s.token_logit!r} is not a number"
    if type(s.top_ids) is not tuple or not s.top_ids or not all(is_int(t) for t in s.top_ids):
        return f"top_ids {s.top_ids!r} is not a non-empty list of ints"
    if type(s.top_logits) is not tuple or len(s.top_logits) != len(s.top_ids):
        return f"top_logits {s.top_logits!r} does not match top_ids"
    if not all(is_number(v) for v in s.top_logits):
        return f"top_logits {s.top_logits!r} are not all numbers"
    return None


def compare(steps, eps=None, expected=None):
    """Judge one candidate's steps (§4). `eps=None` is the strict tier; a number is the bf16 tier.

    A step diverges when the candidate's token is not the judge's top-1. Its margin is
    `m_i = top1_logit - candidate_logit`. In the bf16 tier a divergence with `m_i < eps` is an
    allowed near-tie, and anything larger fails. Non-finite steps are listed, not compared; the
    caller decides whether they fail (R) or invalidate (O).

    `expected` is the candidate's token list. The judge must return exactly one step per token,
    for that token, or the comparison is `incomplete`: a short score list must not pass by
    having fewer steps to fail. A step whose fields have the wrong types (an id that is not an
    `int`, `True` included) is malformed and makes the comparison incomplete too; it is not
    coerced.
    """
    check_eps(eps)
    incomplete = None
    malformed = {i: p for i, s in enumerate(steps) if (p := step_problem(s))}
    if malformed:
        first = min(malformed)
        incomplete = (
            f"malformed judge scores at steps {sorted(malformed)[:10]} "
            f"(step {first}: {malformed[first]})"
        )
    elif expected is None:
        incomplete = "no expected token list, so completeness was not checked"
    elif len(steps) != len(expected):
        incomplete = f"{len(steps)} scored steps for {len(expected)} candidate tokens"
    else:
        wrong = [
            i
            for i, (s, t) in enumerate(zip(steps, expected, strict=True))
            if s.token != t or not is_int(t)
        ]
        if wrong:
            incomplete = f"the judge scored tokens other than the candidate's at steps {wrong[:10]}"
    divergences, allowed, nonfinite, per_step = [], [], [], []
    covered = 0
    for i, s in enumerate(steps):
        if i in malformed:
            per_step.append([None, None, None])
            continue
        if not s.finite:
            nonfinite.append(i)
            per_step.append([s.token, None, None])
            continue
        top1 = s.top_ids[0]
        margin = s.top_logits[0] - s.token_logit
        per_step.append([s.token, top1, margin])
        if eps is not None and len(s.top_logits) > 1 and s.top_logits[0] - s.top_logits[1] < eps:
            covered += 1
        if s.token == top1:
            continue
        entry = {
            "step": i,
            "token": s.token,
            "judge_top1": top1,
            "margin": margin,
            "judge_top": [[a, b] for a, b in zip(s.top_ids, s.top_logits, strict=True)],
        }
        (allowed if eps is not None and margin < eps else divergences).append(entry)
    return {
        "steps": len(steps),
        "divergences": divergences,
        "allowed_near_ties": allowed,
        "nonfinite_steps": nonfinite,
        "allowance_covered_steps": covered if eps is not None else None,
        "epsilon": eps,
        "expected_steps": None if expected is None else len(expected),
        "incomplete": incomplete,
        "per_step": per_step,
    }


def is_int(x):
    return type(x) is int  # bool is a subclass of int, and True == 1


def is_number(x):
    return type(x) in (int, float)


def is_finite(x):
    return is_number(x) and math.isfinite(x)  # 1e400 is valid JSON and decodes to inf


def final_event_problem(event):
    """None if `event` is exactly the final event of the server contract, else the reason."""
    if set(event) != FINAL_KEYS:
        return f"final event keys {sorted(event)}, expected {sorted(FINAL_KEYS)}"
    reason = event["reason"]  # type first: `[] in REASONS` raises TypeError
    if event["done"] is not True or type(reason) is not str or reason not in REASONS:
        return f"final event done={event['done']!r}, reason={reason!r}"
    if not is_int(event["num_tokens"]) or type(event["text"]) is not str:
        return "final event num_tokens is not an integer or text is not a string"
    ids = event["prompt_token_ids"]
    if type(ids) is not list or not all(is_int(t) for t in ids):
        return "final event prompt_token_ids is not a list of integers"
    if event["error"] is not None and type(event["error"]) is not str:
        return "final event error is neither null nor a string"
    timing = event["timing"]
    if type(timing) is not dict or set(timing) != TIMING_KEYS:
        return f"final event timing is not an object with keys {sorted(TIMING_KEYS)}"
    first = timing["t_first_token"]
    if not (is_finite(timing["t_submit"]) and is_finite(timing["t_done"])) or not (
        first is None or is_finite(first)
    ):
        return "final event timing values are not finite numbers"
    return None


class EventReader:
    """Parse SSE lines into (token_ids, final_event), one line at a time. Raises Malformed on any
    contract breach.

    Every event is one `data: <json>` line followed by a blank line (docs/specs/server.md);
    comment lines (":") are ignored. An event not closed by a blank line before the stream ends
    is not delivered (WHATWG SSE), so it breaks the contract too. More than `max_tokens` token
    events is a breach, which also stops a runaway stream early. `raw` collects every line fed,
    so the caller keeps the evidence when a read fails.
    """

    def __init__(self, vocab_size, max_tokens=None, raw=None):
        self.vocab_size, self.max_tokens = vocab_size, max_tokens
        self.raw = [] if raw is None else raw
        self.ids, self.final, self.open_event = [], None, False

    def fail(self, reason):
        raise Malformed(reason, self.raw)

    def feed(self, line):
        self.raw.append(line)
        if line == "":
            self.open_event = False
            return
        if line.startswith(":"):
            return
        if self.open_event:
            self.fail("two data lines without a blank line between events")
        if not line.startswith("data: "):
            self.fail("a line that is not a data event")
        if self.final is not None:
            self.fail("an event after the final event")
        try:
            event = loads_strict(line[len("data: ") :])
        except (ValueError, RecursionError):  # deep nesting raises RecursionError
            self.fail("an event that is not JSON")
        if not isinstance(event, dict):
            self.fail("an event that is not a JSON object")
        self.open_event = True
        if "done" in event:
            problem = final_event_problem(event)
            if problem:
                self.fail(problem)
            self.final = event
            return
        if set(event) != TOKEN_KEYS or type(event["text"]) is not str:
            self.fail(f"token event keys {sorted(event)} or its text type is wrong")
        token = event["token_id"]
        if not is_int(token) or not 0 <= token < self.vocab_size:
            self.fail(f"token id {token!r} is not an integer in [0, {self.vocab_size})")
        self.ids.append(token)
        if self.max_tokens is not None and len(self.ids) > self.max_tokens:
            self.fail(f"more than max_new_tokens={self.max_tokens} token events")

    def finish(self):
        if self.open_event:
            self.fail("the stream ended inside an event (no blank line after it)")
        if self.final is None:
            self.fail("the stream ended without a final event")
        if self.final["num_tokens"] != len(self.ids):
            self.fail(f"num_tokens {self.final['num_tokens']!r} but {len(self.ids)} token events")
        return self.ids, self.final


def read_events(lines, vocab_size, *, max_tokens=None, raw=None):
    """Parse an iterable of SSE lines; see EventReader."""
    reader = EventReader(vocab_size, max_tokens, raw)
    for line in lines:
        reader.feed(line)
    return reader.finish()


_LINE_END = re.compile(rb"\r\n|\r|\n")


def split_lines(buffer, final=False):
    """(complete lines, rest) of `buffer`. SSE ends a line with CRLF, LF or CR (WHATWG), so a
    trailing CR is held back until the next byte shows whether an LF follows, unless `final`."""
    lines, start = [], 0
    for match in _LINE_END.finditer(buffer):
        if match.group() == b"\r" and match.end() == len(buffer) and not final:
            break
        lines.append(buffer[start : match.start()])
        start = match.end()
    return lines, buffer[start:]


class FirstTokenWatch:
    """Feeds raw SSE bytes as they arrive; `feed` returns True once a token event is complete
    (its data line and the blank line closing it), which is when a client has read it (B1-batch
    §3, G1's send rule). A stream that breaks the contract also returns True: the sender must
    not wait on it."""

    def __init__(self, vocab_size):
        self.reader, self.pending, self.done = EventReader(vocab_size), b"", False

    def feed(self, chunk):
        if self.done:
            return True
        lines, self.pending = split_lines(self.pending + chunk)
        try:
            for line in lines:
                text = line.decode("utf-8")
                self.reader.feed(text)
                if text == "" and self.reader.ids:
                    self.done = True
                    break
        except (Malformed, UnicodeDecodeError):
            self.done = True
        return self.done


async def burst(base_url, bodies, *, timeout, deadline, max_bytes=MAX_BODY_BYTES):
    """B1-batch §3, G2: every request at once, in order, each on its own connection. All the
    connections are opened first; then the requests are written back to back in send order, with
    no wait on any response; then every response is read concurrently to EOF. HTTP/1.0, so the
    body is the raw SSE bytes up to the server's close. The engine's arrival order is still
    checked on its trace (`scripts/b1_batch_coverage.py`). Returns per request
    {"status", "content_type", "body", "problem", "t_send_ns", "t_eof_ns"}."""
    import time
    from urllib.parse import urlsplit

    url = urlsplit(base_url)
    records = [{"status": None, "content_type": None, "body": b"", "problem": None,
                "t_send_ns": None, "t_eof_ns": None} for _ in bodies]

    async def connect():
        return await asyncio.wait_for(asyncio.open_connection(url.hostname, url.port), timeout)

    # Connect one after another, so the server accepts them in send order too.
    conns = []
    for _ in bodies:
        try:
            conns.append(await connect())
        except (OSError, TimeoutError) as error:
            conns.append(error)
    for record, conn, body in zip(records, conns, bodies):
        if isinstance(conn, BaseException):
            record["problem"] = f"connection: {type(conn).__name__}: {conn}"
            continue
        data = json.dumps(body).encode()
        head = (f"POST /generate HTTP/1.0\r\nHost: {url.netloc}\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n")
        record["t_send_ns"] = time.perf_counter_ns()
        conn[1].write(head.encode() + data)
        try:
            await conn[1].drain()
        except OSError as error:
            record["problem"] = f"connection: {type(error).__name__}: {error}"

    async def read(record, conn):
        if record["problem"] is not None:
            return
        reader, writer = conn
        raw = b""
        try:
            async with asyncio.timeout(deadline):
                while chunk := await asyncio.wait_for(reader.read(1 << 16), timeout):
                    raw += chunk
                    if len(raw) > max_bytes:
                        record["problem"] = "the response passed the harness's limit"
                        break
        except TimeoutError:
            record["problem"] = f"the request ran past its {deadline} s deadline or a read stalled"
        except OSError as error:
            record["problem"] = f"connection: {type(error).__name__}: {error}"
        finally:
            writer.close()
            record["t_eof_ns"] = time.perf_counter_ns()
        head, sep, rest = raw.partition(b"\r\n\r\n")
        if not sep:
            record["problem"] = record["problem"] or "no HTTP response head"
            return
        lines = head.decode("latin-1").split("\r\n")
        parts = lines[0].split(" ", 2)
        record["status"] = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
        for line in lines[1:]:
            name, _, value = line.partition(":")
            if name.strip().lower() == "content-type":
                record["content_type"] = value.strip()
            if name.strip().lower() == "transfer-encoding":
                record["problem"] = record["problem"] or f"unexpected transfer-encoding {value!r}"
        record["body"] = rest

    await asyncio.gather(*(read(r, c) for r, c in zip(records, conns)))
    return records


def parse_record(record, vocab_size, max_tokens):
    """(token_ids, final_event) from a `burst` record, or raises Malformed: the same checks as
    `stream` applies to a live response."""
    wire = record["body"]
    if record["problem"]:
        raise Malformed(record["problem"], [], wire)
    if record["status"] != 200:
        raise Malformed(f"HTTP {record['status']}", [], wire)
    media = (record["content_type"] or "").split(";")[0].strip().lower()
    if media != "text/event-stream":
        raise Malformed(f"content-type {record['content_type']!r}, not text/event-stream", [],
                        wire)
    lines, rest = split_lines(wire, final=True)
    raw = []
    try:
        if rest:
            raise Malformed("the stream ended inside a line (no line ending)", raw)
        texts = []
        for line in lines:
            try:
                texts.append(line.decode("utf-8"))
            except UnicodeDecodeError:
                raise Malformed("a line that is not UTF-8", raw) from None
        return read_events(texts, vocab_size, max_tokens=max_tokens, raw=raw)
    except Malformed as error:
        error.wire = wire
        raise


def stream(
    base_url,
    prompt,
    max_new_tokens,
    *,
    ignore_eos,
    vocab_size,
    timeout=600,
    deadline=None,
    max_bytes=MAX_BODY_BYTES,
):
    """POST /generate and read the whole stream to EOF. Raises Malformed on any breach.

    `timeout` bounds each read and `deadline` the whole request, from connecting to EOF, in
    seconds. The deadline cancels a read in progress, so an engine that stalls, drips bytes that
    never end a line, keeps sending, or holds the connection open after its final event fails
    instead of hanging the run. A body past `max_bytes` fails too: comment lines are not counted
    as events, so they could otherwise grow the buffer until the deadline. Every body byte
    received stays in the Malformed record as `wire`, and the lines parsed so far as `raw`
    (B1.md §3).
    """
    args = (base_url, prompt, max_new_tokens, ignore_eos, vocab_size, timeout, deadline, max_bytes)
    return asyncio.run(_stream(*args))


async def _stream(
    base_url, prompt, max_new_tokens, ignore_eos, vocab_size, timeout, deadline, max_bytes,
    release=None, release_on="first_token",
):
    """`release`: an asyncio.Event a concurrent sender waits on before sending the next request
    (B1-batch §3, G1): set once the first token event is complete (its closing blank line read),
    and when the request ends, so a sender never waits forever."""
    try:
        return await _stream_inner(base_url, prompt, max_new_tokens, ignore_eos, vocab_size,
                                   timeout, deadline, max_bytes, release, release_on)
    finally:
        if release is not None:
            release.set()


async def _stream_inner(
    base_url, prompt, max_new_tokens, ignore_eos, vocab_size, timeout, deadline, max_bytes,
    release=None, release_on="first_token",
):
    import httpx

    body = {"prompt": prompt, "max_new_tokens": max_new_tokens, "ignore_eos": ignore_eos}
    wire = bytearray()
    reader = EventReader(vocab_size, max_new_tokens)

    def feed(chunks):
        for chunk in chunks:
            try:
                line = chunk.decode("utf-8")
            except UnicodeDecodeError:
                reader.raw.append(chunk.decode("utf-8", errors="replace"))
                reader.fail("a line that is not UTF-8")
            reader.feed(line)
            # A blank line closes an event: once one closes after a token, that token is read.
            if release is not None and release_on == "first_token" and line == "" and reader.ids:
                release.set()

    try:
        async with asyncio.timeout(deadline):
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", f"{base_url}/generate", json=body) as r:
                    if r.status_code != 200:
                        async for chunk in r.aiter_raw():
                            wire += chunk
                            if len(wire) > max_bytes:
                                break
                        raise Malformed(f"HTTP {r.status_code}", [], wire)
                    media = r.headers.get("content-type", "").split(";")[0].strip().lower()
                    if media != "text/event-stream":
                        ctype = r.headers.get("content-type")
                        raise Malformed(f"content-type {ctype!r}, not text/event-stream", [])
                    pending = b""
                    async for chunk in r.aiter_raw():
                        wire += chunk
                        if len(wire) > max_bytes:
                            reader.fail(f"the response body passed {max_bytes} bytes")
                        lines, pending = split_lines(pending + chunk)
                        feed(lines)
                    lines, pending = split_lines(pending, final=True)
                    feed(lines)
                    if pending:
                        reader.fail("the stream ended inside a line (no line ending)")
                    return reader.finish()
    except Malformed as error:
        error.wire = bytes(wire)
        raise
    except TimeoutError:
        reason = f"the request ran past its {deadline} s deadline (connect to EOF)"
        raise Malformed(reason, reader.raw, wire) from None
    except httpx.HTTPError as error:
        reason = f"connection: {type(error).__name__}: {error}"
        raise Malformed(reason, reader.raw, wire) from error


def check_eos(full, stopped, reason, eos_ids):
    """§8: with ignore_eos=false the stream equals the ignore_eos=true stream up to and including
    its first EOS id, and ends with reason "eos"; with no EOS id it is all of it, reason "length".
    """
    first = next((i for i, t in enumerate(full) if t in eos_ids), None)
    expected = full if first is None else full[: first + 1]
    want = "length" if first is None else "eos"
    return {
        "ok": stopped == expected and reason == want,
        "first_eos_step": first,
        "expected_tokens": len(expected),
        "got_tokens": len(stopped),
        "expected_reason": want,
        "got_reason": reason,
    }


def arithmetic_environment(environ=None):
    """D7's environment record: every variable whose name has one of ENV_PREFIXES, with its
    value. A party's entry point takes it before `import torch`, because torch and the CUDA
    libraries read some of these once at start (B1.md §5, D7 item 1(a))."""
    environ = os.environ if environ is None else environ
    return {k: environ[k] for k in sorted(environ) if k.startswith(ENV_PREFIXES)}


def precision_settings(environment):
    """The arithmetic-policy read-back of B1.md §5 (D7), in this process, with the environment
    record taken at launch (`arithmetic_environment`). Read it after the party's last forward
    pass."""
    import torch

    b = torch.backends
    return {
        "environment": dict(environment),
        "allow_tf32": b.cuda.matmul.allow_tf32,
        "fp32_precision": getattr(b.cuda.matmul, "fp32_precision", None),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "allow_bf16_reduced_precision_reduction": (
            b.cuda.matmul.allow_bf16_reduced_precision_reduction
        ),
        "fp16_bf16_reduction_math_sdp": b.cuda.fp16_bf16_reduction_math_sdp_allowed(),
        # The same getters torch.nn.attention.sdpa_kernel reads (torch 2.15).
        "sdp_enabled": {
            n: bool(getattr(torch._C, f"_get_{n}_sdp_enabled")()) for n in SDP_BACKENDS
        },
        "cudnn_allow_tf32": b.cudnn.allow_tf32,  # recorded only: no convolutions
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),  # recorded only
    }


def policy_problems(settings, fp32):
    """Where one party's read-back breaks the pinned policy (B1.md §5, D7); [] if it holds.

    The pinned values, exactly one SDPA backend (math if fp32), both recorded-only fields as
    booleans, and an environment record holding no variable D7 forbids.
    """
    if type(settings) is not dict:
        return [f"the read-back is not a record: {settings!r}"]
    problems = [
        f"{key} is {settings.get(key, 'missing')!r}, pinned {want!r}"
        for key, want in PINNED.items()
        if key not in settings or settings[key] != want or type(settings[key]) is not type(want)
    ]
    problems += [
        f"recorded-only {key} is {settings.get(key, 'missing')!r}, not a boolean"
        for key in RECORDED_ONLY
        if type(settings.get(key)) is not bool
    ]
    env = settings.get("environment")
    if type(env) is not dict:
        problems.append(f"no environment record taken at launch, got {env!r}")
    else:
        forbidden = sorted(k for k in env if str(k).startswith(ENV_PREFIXES) and k not in ENV_ALLOWED)
        if forbidden:
            problems.append(f"variables D7 forbids were set at launch: {forbidden}")
    sdp = settings.get("sdp_enabled")
    if type(sdp) is not dict or set(sdp) != set(SDP_BACKENDS):
        return problems + [f"sdp_enabled must name exactly {list(SDP_BACKENDS)}, got {sdp!r}"]
    enabled = sorted(name for name, on in sdp.items() if on is True)
    if len(enabled) != 1:
        problems.append(f"exactly one SDPA backend must be enabled, got {enabled}")
    elif fp32 and enabled != [FP32_BACKEND]:
        problems.append(f"an fp32 party must use the {FP32_BACKEND} backend, got {enabled}")
    return problems


def policy_key(settings):
    """The read-back values a bf16 gate run must share with its calibration run."""
    return {k: settings.get(k) for k in (*PINNED, "sdp_enabled")}


# Git runs with an environment of its own: an inherited GIT_DIR, GIT_WORK_TREE or replace object
# must not decide which bytes count as the committed result.
GIT_ENVIRONMENT = {
    "PATH": os.defpath,
    "LC_ALL": "C.UTF-8",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_NO_REPLACE_OBJECTS": "1",
}
SHA = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")  # SHA-1 or SHA-256 object names


def _git(repo, *args):
    run = subprocess.run(["git", *args], cwd=repo, env=GIT_ENVIRONMENT, capture_output=True)
    if run.returncode:
        message = run.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"git {' '.join(args)} exited {run.returncode}: {message}")
    return run.stdout


def load_calibration(path, *, repo, commit):
    """The committed calibration result (B1.md §6 item 11, order step 3): the `calibration`
    argument of `run_b1` and `summarize` in the bf16 tier.

    The record is read from the Git blob at `commit:path`, never from a file alone. `commit` must
    be a full object name and an ancestor of the checkout's HEAD, and the working copy at `path`
    must equal that blob, so a result edited or never committed cannot load. NaN and Infinity
    are refused. Returns {file, commit, blob, sha256, record}.
    """
    if type(commit) is not str or not SHA.fullmatch(commit):
        raise ValueError(f"the calibration needs the full sha of its commit, got {commit!r}")
    top = Path(_git(repo, "rev-parse", "--show-toplevel").decode().strip()).resolve()
    full = (Path(repo).resolve() / path).resolve()
    if not full.is_relative_to(top):
        raise ValueError(f"{full} is outside the repository {top}")
    relative = full.relative_to(top).as_posix()
    _git(top, "cat-file", "-e", f"{commit}^{{commit}}")
    if subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
        cwd=top,
        env=GIT_ENVIRONMENT,
        capture_output=True,
    ).returncode:
        raise ValueError(f"commit {commit} is not an ancestor of this checkout's HEAD")
    blob = _git(top, "rev-parse", "--verify", f"{commit}:{relative}").decode().strip()
    data = _git(top, "cat-file", "blob", blob)
    if not full.is_file() or full.read_bytes() != data:
        raise ValueError(f"{relative} in the working copy is not the blob committed at {commit}")
    return {
        "file": relative,
        "commit": commit,
        "blob": blob,
        "sha256": hashlib.sha256(data).hexdigest(),
        "record": loads_strict(data),
    }


def calibration_problems(calibration, eps):
    """Why `calibration` cannot supply this run's ε (B1.md §6 item 11); [] if it can.

    The record must say the attempt was valid, hold the full δ summary, and give an ε that is
    item 4's rounding of its maximum and the ε this run uses. Its "bf16" process must pass D7
    with one backend, and every other process as fp32.
    """
    envelope = {"file", "commit", "blob", "sha256", "record"}
    if type(calibration) is not dict or set(calibration) != envelope:
        return ["the calibration is not a committed result loaded by load_calibration"]
    out = []
    for key in ("commit", "blob"):
        if type(calibration[key]) is not str or not SHA.fullmatch(calibration[key]):
            out.append(f"calibration {key} {calibration[key]!r} is not a full Git object name")
    digest = calibration["sha256"]
    if type(digest) is not str or not re.fullmatch(r"[0-9a-f]{64}", digest):
        out.append(f"calibration sha256 {digest!r} is not a sha256 hex digest")
    rec = calibration["record"]
    if type(rec) is not dict:
        return out + ["the calibration record is not an object"]
    if rec.get("valid") is not True or rec.get("invalid") != []:
        out.append(f"the calibration attempt is not valid: {rec.get('invalid')!r}")
    delta = rec.get("delta")
    delta = delta if type(delta) is dict else {}
    n, top = delta.get("n"), delta.get("max")
    if n != CALIBRATION_N or not is_int(n):
        out.append(f"the calibration holds {n!r} δ values, not {CALIBRATION_N}")
    if not is_number(top) or not math.isfinite(top) or top < 0:
        out.append(f"the calibration's max δ {top!r} is not a finite number >= 0")
    elif rec.get("epsilon") != epsilon_from_max(top) or not is_number(rec.get("epsilon")):
        want = epsilon_from_max(top)
        out.append(f"the calibration's ε {rec.get('epsilon')!r} is not {want} (max δ {top})")
    if eps != rec.get("epsilon"):
        out.append(f"this run's ε {eps!r} is not the calibration's {rec.get('epsilon')!r}")
    processes = rec.get("settings")
    if type(processes) is not dict or BF16_PROCESS not in processes or len(processes) < 2:
        return out + [f"the calibration needs a {BF16_PROCESS!r} process and an fp32 process"]
    for name, readback in processes.items():
        fp32 = name != BF16_PROCESS
        out += [f"calibration process {name}: {x}" for x in policy_problems(readback, fp32)]
    return out


def calibration_evidence(calibration):
    """What the B1 result keeps of the calibration it took ε from (B1.md §6 item 11, §9)."""
    if type(calibration) is not dict or type(calibration.get("record")) is not dict:
        return calibration
    rec = calibration["record"]
    kept = ("valid", "invalid", "delta", "epsilon", "settings")
    provenance = ("file", "commit", "blob", "sha256")
    return {k: calibration.get(k) for k in provenance} | {
        k: rec.get(k) for k in kept
    }


def token_problems(tokens, vocab_size):
    """Steps of a token list that are not ids: an `int` (not a bool) in [0, vocab_size)."""
    return [i for i, t in enumerate(tokens) if not is_int(t) or not 0 <= t < vocab_size]


SENDING = ("sequential", "staggered", "all")



def capture_concurrent(base_url, requests, sending, *, vocab_size, timeout=600, deadline=None,
                       max_bytes=MAX_BODY_BYTES):
    """Send `requests` ([(text, max_new_tokens, ignore_eos)]) to one server concurrently and read
    every stream to EOF (B1-batch §3). "all": every request at once, in order (`burst`).
    "staggered": request k+1 starts once request k's first token event has been read.
    Returns, per request, (token_ids, final_event) or the Malformed it raised."""
    if sending not in ("staggered", "all"):
        raise ValueError(f"sending must be 'staggered' or 'all', got {sending!r}")

    release_on = "first_token"

    async def one(req, release):
        text, n, ignore_eos = req
        try:
            return await _stream(base_url, text, n, ignore_eos, vocab_size, timeout, deadline,
                                 max_bytes, release, release_on)
        except Malformed as error:
            return error

    async def main():
        if sending == "all":
            bodies = [{"prompt": text, "max_new_tokens": n, "ignore_eos": ignore_eos}
                      for text, n, ignore_eos in requests]
            records = await burst(base_url, bodies, timeout=timeout, deadline=deadline,
                                  max_bytes=max_bytes)
            out = []
            for record, (_, n, _) in zip(records, requests):
                try:
                    out.append(parse_record(record, vocab_size, n))
                except Malformed as error:
                    out.append(error)
            return out
        tasks = []
        for req in requests:
            release = asyncio.Event()
            tasks.append(asyncio.create_task(one(req, release)))
            await release.wait()
        return [await t for t in tasks]

    return asyncio.run(main())


def run_b1(
    prompts,
    *,
    base_url,
    encode,
    vocab_size,
    eos_ids,
    max_new_tokens,
    r_score,
    o_score,
    r_greedy,
    eps=None,
    settings=None,
    calibration=None,
    timeout=600,
    deadline=None,
    sending="sequential",
    coverage=None,
):
    """Run B1 over `prompts` ([(prompt_id, text)]) against the server at `base_url`.

    `sending`: "sequential" (Phases 1–2: one stream at a time) or, for B1 at batch > 1
    (docs/prereg/B1-batch.md §2–§3), "staggered" or "all": the 2 × len(prompts) streams, in the
    order prompt 0 true, prompt 0 false, prompt 1 true, …, are all captured concurrently first
    (`capture_concurrent`), then judged exactly as in the sequential mode. Those modes need
    `coverage(sent)`: given, per request in send order, {"prompt_ids", "t_submit", "tokens"}
    (from its final event and token events; None for a malformed stream), it returns the engine-trace coverage of
    `scripts/b1_batch_coverage.check`. The summary's verdict is then B1-batch §5's (see
    `apply_batch_verdict`): a batch run never passes on B1.md's verdict alone.

    `r_greedy(prompt_ids)` is R's own continuation of `max_new_tokens` tokens, EOS ignored, for
    R judged by O. Its ids are checked like E's before O scores them. `timeout` bounds each HTTP
    read and `deadline` each whole request, in seconds: a stream that stalls or runs on is
    malformed, so a bad engine fails B1 instead of hanging it. `settings` maps each party in
    PARTIES to its `precision_settings()` read-back. In the bf16 tier, `calibration` is the
    committed calibration result from `load_calibration`, and `eps` must be its ε (see
    `summarize`). Returns {"prompts": [...], "summary": {...}}.
    """
    check_eps(eps)
    if not is_int(max_new_tokens) or max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be an integer >= 1, got {max_new_tokens!r}")
    eos_ids = set(eos_ids)
    if sending not in SENDING:
        raise ValueError(f"sending must be one of {SENDING}, got {sending!r}")
    captured = None
    if sending != "sequential" and coverage is None:
        raise ValueError("a concurrent run needs `coverage`: B1-batch §5 judges the engine trace")
    if sending != "sequential":
        flat = capture_concurrent(
            base_url,
            [(text, max_new_tokens, flag) for _, text in prompts for flag in (True, False)],
            sending, vocab_size=vocab_size, timeout=timeout, deadline=deadline)
        captured = [flat[i:i + 2] for i in range(0, len(flat), 2)]
        sent = []
        for (_, text), pair in zip(prompts, captured):
            for result in pair:
                bad = isinstance(result, Malformed)
                sent.append({"prompt_ids": list(encode(text)),
                             "t_submit": None if bad else result[1]["timing"]["t_submit"],
                             "tokens": None if bad else list(result[0])})
    records = []
    for index, (prompt_id, text) in enumerate(prompts):
        ids = list(encode(text))
        rec = {"prompt": prompt_id, "prompt_tokens": len(ids)}
        records.append(rec)
        try:
            if captured is not None:
                for result in captured[index]:
                    if isinstance(result, Malformed):
                        raise result
                (full, final), (stopped, final_eos) = captured[index]
            else:
                full, final = stream(
                    base_url,
                    text,
                    max_new_tokens,
                    ignore_eos=True,
                    vocab_size=vocab_size,
                    timeout=timeout,
                    deadline=deadline,
                )
                stopped, final_eos = stream(
                    base_url,
                    text,
                    max_new_tokens,
                    ignore_eos=False,
                    vocab_size=vocab_size,
                    timeout=timeout,
                    deadline=deadline,
                )
        except Malformed as error:
            rec["malformed"] = error.record()
            continue
        problems = []
        for name, f in (("ignore_eos=true", final), ("ignore_eos=false", final_eos)):
            if f.get("prompt_token_ids") != ids:
                problems.append(f"{name}: prompt_token_ids differ from the harness's tokenisation")
        if len(full) != max_new_tokens or final.get("reason") != "length":
            problems.append(
                f"ignore_eos=true streamed {len(full)} tokens, reason "
                f"{final.get('reason')!r}; expected {max_new_tokens}, 'length'"
            )
        rec["stream_problems"] = problems
        rec["e_tokens"] = full
        rec["eos"] = check_eos(full, stopped, final_eos.get("reason"), eos_ids)
        r_tokens = list(r_greedy(ids))
        bad = token_problems(r_tokens, vocab_size)
        rec["r_tokens"] = [t if is_int(t) else repr(t) for t in r_tokens]  # JSON-ready
        rec["r_problems"] = []
        if len(r_tokens) != max_new_tokens:
            rec["r_problems"].append(
                f"R's own continuation has {len(r_tokens)} tokens; expected {max_new_tokens}"
            )
        if bad:
            rec["r_problems"].append(
                f"R's own continuation at steps {bad[:10]} is not an integer in [0, {vocab_size})"
            )
        rec["r_reached_eos"] = not bad and any(t in eos_ids for t in r_tokens)
        rec["e_by_r"] = compare(r_score(ids, full), eps, full)
        rec["e_by_o"] = compare(o_score(ids, full), eps, full)
        # Both fp32: strict. Ids that are not ids are never scored; R's problem fails the prompt.
        rec["r_by_o"] = None if bad else compare(o_score(ids, r_tokens), None, r_tokens)
    result = {"prompts": records, "summary": summarize(records, eps, settings, calibration)}
    if captured is not None:
        result["coverage"] = coverage(sent)
        apply_batch_verdict(result["summary"], result["coverage"])
    return result


def apply_batch_verdict(summary, coverage):
    """B1-batch §5 in place: B1.md's verdict moves to `b1_verdict`, and `verdict` becomes the
    batch verdict (validity, then correctness, then trace coverage), lower-cased like B1.md's."""
    from scripts.b1_batch_coverage import verdict

    batch = verdict(summary, coverage)
    summary["b1_verdict"] = summary["verdict"]
    summary["verdict"] = batch["verdict"].lower()
    summary["batch_reasons"] = batch["reasons"]
    return summary


def evidence_problems(eps, settings, calibration):
    """Why the run cannot count, from its arithmetic-policy evidence (B1.md §5, D7).

    Every party must report a read-back. R and O are always fp32; E is fp32 in the strict tier.
    In the bf16 tier the run's ε must come from a valid calibration result (§6 item 11), and E
    must match the calibration's bf16 process.
    """
    settings = settings or {}
    out = [f"no arithmetic-policy read-back for party {p}" for p in PARTIES if p not in settings]
    for party in PARTIES:
        if party in settings:
            fp32 = party != "E" or eps is None
            out += [f"{party}: {x}" for x in policy_problems(settings[party], fp32)]
    if eps is not None:
        problems = calibration_problems(calibration, eps)
        out += problems
        if not problems and "E" in settings:
            bf16 = calibration["record"]["settings"][BF16_PROCESS]
            if policy_key(settings["E"]) != policy_key(bf16):
                out.append("E's arithmetic policy differs from the calibration's bf16 process")
    return out


def summarize(records, eps=None, settings=None, calibration=None):
    """The verdict: "invalid" beats "fail" beats "pass"."""
    check_eps(eps)
    failures, invalid = [], evidence_problems(eps, settings, calibration)
    if not records:
        invalid.append("no prompts were judged")
    bf16 = ("e_by_r", "e_by_o") if eps is not None else ()  # R by O is always strict
    totals = {
        c: {
            "steps": 0,
            "divergent_steps": 0,
            "divergent_prompts": 0,
            "allowed_near_ties": 0,
            "allowance_covered_steps": 0 if c in bf16 else None,
        }
        for c in COMPARISONS
    }
    for rec in records:
        p = rec["prompt"]
        if "malformed" in rec:
            failures.append(f"{p}: malformed stream: {rec['malformed']['reason']}")
            continue
        failures += [f"{p}: {problem}" for problem in rec["stream_problems"]]
        failures += [f"{p}: {problem}" for problem in rec.get("r_problems", [])]
        if not rec["eos"]["ok"]:
            failures.append(f"{p}: EOS check failed: {rec['eos']}")
        for c in COMPARISONS:
            r, t = rec.get(c), totals[c]
            if r is None:  # only R by O may be skipped, and only when R's ids already fail
                if c != "r_by_o" or not rec.get("r_problems"):
                    invalid.append(f"{p}: the {c} comparison is missing")
                continue
            want = eps if c in bf16 else None
            if r["epsilon"] != want or type(r["epsilon"]) is not type(want):
                invalid.append(f"{p}: {c} was compared with ε={r['epsilon']!r}, not {want!r}")
                continue
            t["steps"] += r["steps"]
            t["divergent_steps"] += len(r["divergences"])
            t["divergent_prompts"] += bool(r["divergences"])
            t["allowed_near_ties"] += len(r["allowed_near_ties"])
            if c in bf16:
                t["allowance_covered_steps"] += r["allowance_covered_steps"]
            if r["divergences"]:
                steps = [d["step"] for d in r["divergences"]]
                failures.append(f"{p}: {c} diverges at steps {steps}")
            # The judge's own breakage: R is Bellows' code, so it fails B1; O is the oracle, so a
            # broken O makes the run invalid.
            judged_by_r = c == "e_by_r"
            if r["nonfinite_steps"]:
                where = f"{p}: {c} non-finite logits at steps {r['nonfinite_steps']}"
                (failures if judged_by_r else invalid).append(where)
            if r["incomplete"]:
                (failures if judged_by_r else invalid).append(f"{p}: {c} {r['incomplete']}")
    reached = sum(bool(rec.get("r_reached_eos")) for rec in records)
    return {
        "tier": "strict" if eps is None else "bf16",
        "epsilon": eps,
        "verdict": "invalid" if invalid else "fail" if failures else "pass",
        "failures": failures,
        "invalid": invalid,
        "comparisons": totals,
        "allowance_coverage": (
            {
                c: totals[c]["allowance_covered_steps"] / totals[c]["steps"]
                for c in bf16
                if totals[c]["steps"]
            }
            if eps is not None
            else None
        ),
        "eos_coverage": {
            "prompts_reaching_eos_under_r": reached,
            "prompts": len(records),
            "note": "EOS path not exercised" if reached == 0 else None,
        },
        "settings": settings,
        "calibration": calibration_evidence(calibration) if eps is not None else None,
    }
