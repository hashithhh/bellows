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
"""

import json
import math
import time
from dataclasses import dataclass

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


class Malformed(Exception):
    """The stream broke the server contract (docs/specs/server.md). It fails B1 for that prompt."""

    def __init__(self, reason, raw):
        super().__init__(reason)
        self.reason, self.raw = reason, list(raw)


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
    """A judge from `last_logits(prefix_ids) -> 1-D logits`: one full forward per step."""

    def score(prompt_ids, continuation):
        steps = []
        for i, token in enumerate(continuation):
            prefix = list(prompt_ids) + list(continuation[:i])
            top_ids, top_logits, finite, xs = rank(last_logits(prefix), top_k)
            steps.append(Step(int(token), float(xs[token]), top_ids, top_logits, finite))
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


def reference_judge(reference, model, top_k=TOP_K):
    """R through `reference.score` (docs/specs/reference.md).

    `score` returns only the top-k and the candidate's logit, so R reports whether the whole logit
    row was finite (`StepScore.all_finite`); a -inf at a low rank never reaches the top-k.
    """

    def score(prompt_ids, continuation):
        out = reference.score(model, list(prompt_ids), list(continuation), top_k=top_k)
        return [
            Step(
                int(s.token),
                float(s.token_logit),
                tuple(s.top_ids),
                tuple(s.top_logits),
                s.all_finite is True
                and all(math.isfinite(v) for v in (s.token_logit, *s.top_logits)),
            )
            for s in out
        ]

    return score


def check_eps(eps):
    """ε is None (strict tier) or a finite number >= 0 (B1.md §6 item 9). Anything else is a bug
    in the caller, and an infinite ε would allow every divergence."""
    if eps is None:
        return
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps < 0:
        raise ValueError(f"epsilon must be None or a finite number >= 0, got {eps!r}")


def compare(steps, eps=None, expected=None):
    """Judge one candidate's steps (§4). `eps=None` is the strict tier; a number is the bf16 tier.

    A step diverges when the candidate's token is not the judge's top-1. Its margin is
    `m_i = top1_logit - candidate_logit`. In the bf16 tier a divergence with `m_i < eps` is an
    allowed near-tie, and anything larger fails. Non-finite steps are listed, not compared; the
    caller decides whether they fail (R) or invalidate (O).

    `expected` is the candidate's token list. The judge must return exactly one step per token,
    for that token, or the comparison is `incomplete`: a short score list must not pass by
    having fewer steps to fail.
    """
    check_eps(eps)
    incomplete = None
    if expected is None:
        incomplete = "no expected token list, so completeness was not checked"
    elif len(steps) != len(expected):
        incomplete = f"{len(steps)} scored steps for {len(expected)} candidate tokens"
    else:
        wrong = [i for i, (s, t) in enumerate(zip(steps, expected, strict=True)) if s.token != t]
        if wrong:
            incomplete = f"the judge scored tokens other than the candidate's at steps {wrong[:10]}"
    divergences, allowed, nonfinite, per_step = [], [], [], []
    covered = 0
    for i, s in enumerate(steps):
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


def final_event_problem(event):
    """None if `event` is exactly the final event of the server contract, else the reason."""
    if set(event) != FINAL_KEYS:
        return f"final event keys {sorted(event)}, expected {sorted(FINAL_KEYS)}"
    if event["done"] is not True or event["reason"] not in REASONS:
        return f"final event done={event['done']!r}, reason={event['reason']!r}"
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
    if not (is_number(timing["t_submit"]) and is_number(timing["t_done"])) or not (
        first is None or is_number(first)
    ):
        return "final event timing values are not numbers"
    return None


def read_events(lines, vocab_size, *, max_tokens=None, raw=None):
    """Parse SSE lines into (token_ids, final_event). Raises Malformed on any contract breach.

    Every event is one `data: <json>` line followed by a blank line (docs/specs/server.md);
    comment lines (":") are ignored. An event not closed by a blank line before the stream ends
    is not delivered (WHATWG SSE), so it breaks the contract too. More than `max_tokens` token
    events is a breach, which also stops a runaway stream early. `raw` collects every line read,
    so the caller keeps the evidence when a read fails.
    """
    raw = [] if raw is None else raw
    ids, final, open_event = [], None, False
    for line in lines:
        raw.append(line)
        if line == "":
            open_event = False
            continue
        if line.startswith(":"):
            continue
        if open_event:
            raise Malformed("two data lines without a blank line between events", raw)
        if not line.startswith("data: "):
            raise Malformed("a line that is not a data event", raw)
        if final is not None:
            raise Malformed("an event after the final event", raw)
        try:
            event = json.loads(line[len("data: ") :])
        except ValueError:
            raise Malformed("an event that is not JSON", raw) from None
        if not isinstance(event, dict):
            raise Malformed("an event that is not a JSON object", raw)
        open_event = True
        if "done" in event:
            problem = final_event_problem(event)
            if problem:
                raise Malformed(problem, raw)
            final = event
            continue
        if set(event) != TOKEN_KEYS or type(event["text"]) is not str:
            raise Malformed(f"token event keys {sorted(event)} or its text type is wrong", raw)
        token = event["token_id"]
        if not is_int(token) or not 0 <= token < vocab_size:
            raise Malformed(f"token id {token!r} is not an integer in [0, {vocab_size})", raw)
        ids.append(token)
        if max_tokens is not None and len(ids) > max_tokens:
            raise Malformed(f"more than max_new_tokens={max_tokens} token events", raw)
    if open_event:
        raise Malformed("the stream ended inside an event (no blank line after it)", raw)
    if final is None:
        raise Malformed("the stream ended without a final event", raw)
    if final["num_tokens"] != len(ids):
        raise Malformed(f"num_tokens {final['num_tokens']!r} but {len(ids)} token events", raw)
    return ids, final


def stream(base_url, prompt, max_new_tokens, *, ignore_eos, vocab_size, timeout=600, deadline=None):
    """POST /generate and read the whole stream. Raises Malformed on any breach.

    `timeout` bounds each read and `deadline` the whole stream, in seconds, so an engine that
    stalls, or keeps sending, fails instead of hanging the run. On a failed read, the lines
    already read stay in the Malformed record (B1.md §3).
    """
    import httpx

    body = {"prompt": prompt, "max_new_tokens": max_new_tokens, "ignore_eos": ignore_eos}
    raw = []
    end = None if deadline is None else time.monotonic() + deadline

    def lines(response):
        for line in response.iter_lines():
            if end is not None and time.monotonic() > end:
                raise Malformed(f"the stream ran past its {deadline} s deadline", raw + [line])
            yield line

    try:
        with httpx.Client(timeout=timeout) as client:
            with client.stream("POST", f"{base_url}/generate", json=body) as r:
                if r.status_code != 200:
                    raise Malformed(f"HTTP {r.status_code}", [r.read().decode(errors="replace")])
                media = r.headers.get("content-type", "").split(";")[0].strip().lower()
                if media != "text/event-stream":
                    ctype = r.headers.get("content-type")
                    raise Malformed(f"content-type {ctype!r}, not text/event-stream", [])
                return read_events(lines(r), vocab_size, max_tokens=max_new_tokens, raw=raw)
    except httpx.HTTPError as error:
        raise Malformed(f"connection: {type(error).__name__}: {error}", raw) from error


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


def precision_settings():
    """The arithmetic-policy read-back of B1.md §5 (D7), in this process. Read it after the
    party's last forward pass."""
    import torch

    b = torch.backends
    return {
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
    """Where one party's read-back breaks the pinned policy (B1.md §5, D7); [] if it holds."""
    problems = [
        f"{key} is {settings.get(key, 'missing')!r}, pinned {want!r}"
        for key, want in PINNED.items()
        if key not in settings or settings[key] != want or type(settings[key]) is not type(want)
    ]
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
):
    """Run B1 over `prompts` ([(prompt_id, text)]) against the server at `base_url`.

    `r_greedy(prompt_ids)` is R's own continuation of `max_new_tokens` tokens, EOS ignored, for
    R judged by O. `timeout` bounds each HTTP read and `deadline` each whole stream, in seconds:
    a stream that stalls or runs on is malformed, so a bad engine fails B1 instead of hanging it.
    `settings` maps each party in PARTIES to its `precision_settings()` read-back; `calibration`
    is the calibration run's read-back, required in the bf16 tier (see `summarize`).
    Returns {"prompts": [...], "summary": {...}}.
    """
    check_eps(eps)
    if not is_int(max_new_tokens) or max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be an integer >= 1, got {max_new_tokens!r}")
    eos_ids = set(eos_ids)
    records = []
    for prompt_id, text in prompts:
        ids = list(encode(text))
        rec = {"prompt": prompt_id, "prompt_tokens": len(ids)}
        records.append(rec)
        try:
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
            rec["malformed"] = {"reason": error.reason, "raw": error.raw}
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
        rec["r_tokens"] = r_tokens
        rec["r_problems"] = (
            []
            if len(r_tokens) == max_new_tokens
            else [f"R's own continuation has {len(r_tokens)} tokens; expected {max_new_tokens}"]
        )
        rec["r_reached_eos"] = any(t in eos_ids for t in r_tokens)
        rec["e_by_r"] = compare(r_score(ids, full), eps, full)
        rec["e_by_o"] = compare(o_score(ids, full), eps, full)
        rec["r_by_o"] = compare(o_score(ids, r_tokens), None, r_tokens)  # both fp32: strict
    return {"prompts": records, "summary": summarize(records, eps, settings, calibration)}


def evidence_problems(eps, settings, calibration):
    """Why the run cannot count, from its arithmetic-policy evidence (B1.md §5, D7).

    Every party must report a read-back. R and O are always fp32; E is fp32 in the strict tier.
    In the bf16 tier E must also match the calibration run its ε came from.
    """
    settings = settings or {}
    out = [f"no arithmetic-policy read-back for party {p}" for p in PARTIES if p not in settings]
    for party in PARTIES:
        if party in settings:
            fp32 = party != "E" or eps is None
            out += [f"{party}: {x}" for x in policy_problems(settings[party], fp32)]
    if eps is not None:
        if calibration is None:
            out.append("bf16 tier without the calibration run's arithmetic-policy read-back")
        elif "E" in settings and policy_key(settings["E"]) != policy_key(calibration):
            out.append("E's arithmetic policy differs from the calibration run's")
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
            r, t = rec[c], totals[c]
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
    }
