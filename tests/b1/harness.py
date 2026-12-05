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
from dataclasses import dataclass

TOP_K = 5
COMPARISONS = ("e_by_r", "e_by_o", "r_by_o")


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

    Limit: `score` returns the top-k and the candidate's logit, so finiteness is checked on those
    values only. A NaN elsewhere in R's logits goes unseen unless it reaches them.
    """

    def score(prompt_ids, continuation):
        out = reference.score(model, list(prompt_ids), list(continuation), top_k=top_k)
        return [
            Step(
                int(s.token),
                float(s.token_logit),
                tuple(s.top_ids),
                tuple(s.top_logits),
                all(math.isfinite(v) for v in (s.token_logit, *s.top_logits)),
            )
            for s in out
        ]

    return score


def compare(steps, eps=None):
    """Judge one candidate's steps (§4). `eps=None` is the strict tier; a number is the bf16 tier.

    A step diverges when the candidate's token is not the judge's top-1. Its margin is
    `m_i = top1_logit - candidate_logit`. In the bf16 tier a divergence with `m_i < eps` is an
    allowed near-tie, and anything larger fails. Non-finite steps are listed, not compared; the
    caller decides whether they fail (R) or invalidate (O).
    """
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
        "per_step": per_step,
    }


def read_events(lines, vocab_size):
    """Parse SSE lines into (token_ids, final_event). Raises Malformed on any contract breach."""
    raw, ids, final = [], [], None
    for line in lines:
        raw.append(line)
        if not line or line.startswith(":"):
            continue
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
        if event.get("done") is True:
            final = event
            continue
        token = event.get("token_id")
        if type(token) is not int or not 0 <= token < vocab_size:
            raise Malformed(f"token id {token!r} is not an integer in [0, {vocab_size})", raw)
        ids.append(token)
    if final is None:
        raise Malformed("the stream ended without a final event", raw)
    if final.get("num_tokens") != len(ids):
        raise Malformed(f"num_tokens {final.get('num_tokens')!r} but {len(ids)} token events", raw)
    return ids, final


def stream(base_url, prompt, max_new_tokens, *, ignore_eos, vocab_size, timeout=600):
    """POST /generate and read the whole stream. Raises Malformed on any breach."""
    import httpx

    body = {"prompt": prompt, "max_new_tokens": max_new_tokens, "ignore_eos": ignore_eos}
    try:
        with httpx.Client(timeout=timeout) as client:
            with client.stream("POST", f"{base_url}/generate", json=body) as r:
                if r.status_code != 200:
                    raise Malformed(f"HTTP {r.status_code}", [r.read().decode(errors="replace")])
                return read_events(r.iter_lines(), vocab_size)
    except httpx.HTTPError as error:
        raise Malformed(f"connection: {type(error).__name__}: {error}", []) from error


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
    """The settings §5 requires each party to record, read in this process."""
    import torch

    b = torch.backends
    return {
        "allow_tf32": b.cuda.matmul.allow_tf32,
        "fp32_precision": getattr(b.cuda.matmul, "fp32_precision", None),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_allow_tf32": b.cudnn.allow_tf32,
        "allow_bf16_reduced_precision_reduction": (
            b.cuda.matmul.allow_bf16_reduced_precision_reduction
        ),
        "sdp_enabled": {
            "flash": b.cuda.flash_sdp_enabled(),
            "mem_efficient": b.cuda.mem_efficient_sdp_enabled(),
            "math": b.cuda.math_sdp_enabled(),
            "cudnn": b.cuda.cudnn_sdp_enabled(),
        },
    }


def tf32_in_use(settings):
    """§5: TF32 makes a strict run invalid."""
    return (
        settings["allow_tf32"] is True
        or settings["fp32_precision"] == "tf32"
        or settings["float32_matmul_precision"] != "highest"
    )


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
    timeout=600,
):
    """Run B1 over `prompts` ([(prompt_id, text)]) against the server at `base_url`.

    `r_greedy(prompt_ids)` is R's own continuation of `max_new_tokens` tokens, EOS ignored, for
    R judged by O. `timeout` bounds each HTTP read in seconds: a stream that stalls longer is
    malformed, so a hanging engine fails B1 instead of hanging it. `settings` maps party name to
    `precision_settings()` output; any party with TF32 makes the run invalid.
    Returns {"prompts": [...], "summary": {...}}.
    """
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
            )
            stopped, final_eos = stream(
                base_url,
                text,
                max_new_tokens,
                ignore_eos=False,
                vocab_size=vocab_size,
                timeout=timeout,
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
        rec["r_reached_eos"] = any(t in eos_ids for t in r_tokens)
        rec["e_by_r"] = compare(r_score(ids, full), eps)
        rec["e_by_o"] = compare(o_score(ids, full), eps)
        rec["r_by_o"] = compare(o_score(ids, r_tokens), None)  # both fp32: always strict
    return {"prompts": records, "summary": summarize(records, eps, settings)}


def summarize(records, eps=None, settings=None):
    """The verdict: "invalid" beats "fail" beats "pass"."""
    failures, invalid = [], []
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
    for party, s in (settings or {}).items():
        if tf32_in_use(s):
            invalid.append(f"{party} ran fp32 matmuls as TF32: {s}")
    for rec in records:
        p = rec["prompt"]
        if "malformed" in rec:
            failures.append(f"{p}: malformed stream: {rec['malformed']['reason']}")
            continue
        failures += [f"{p}: {problem}" for problem in rec["stream_problems"]]
        if not rec["eos"]["ok"]:
            failures.append(f"{p}: EOS check failed: {rec['eos']}")
        for c in COMPARISONS:
            r, t = rec[c], totals[c]
            t["steps"] += r["steps"]
            t["divergent_steps"] += len(r["divergences"])
            t["divergent_prompts"] += bool(r["divergences"])
            t["allowed_near_ties"] += len(r["allowed_near_ties"])
            if c in bf16:
                t["allowance_covered_steps"] += r["allowance_covered_steps"]
            if r["divergences"]:
                steps = [d["step"] for d in r["divergences"]]
                failures.append(f"{p}: {c} diverges at steps {steps}")
            if r["nonfinite_steps"]:
                where = f"{p}: {c} non-finite logits at steps {r['nonfinite_steps']}"
                (failures if c == "e_by_r" else invalid).append(where)  # R fails, O invalidates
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
