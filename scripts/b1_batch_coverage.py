"""B1 at batch > 1: coverage from the engine trace and the run's verdict (docs/prereg/B1-batch.md
§4–§5).

`check(trace, prompts, run)` reads the batch engine's trace (`BatchEngine.trace`) and says, per
registered requirement, whether the run exercised it. `verdict(summary, coverage)` applies §5's
table to the harness summary (B1.md's verdict) and the coverage. Pure functions: no GPU.
"""

import subprocess

MAX_BATCH = 16
G1_MIN_JOINS = 30
RULES = ("docs/prereg/B1.md", "docs/prereg/B1-batch.md")


def rules_sha(root):
    """The last commit that changed the B1 rules (B1-batch §6: recorded per attempt)."""
    out = subprocess.run(["git", "-C", str(root), "log", "-1", "--format=%H", "--", *RULES],
                         check=True, capture_output=True, text=True)
    return out.stdout.strip()


def resume_problems(trace):
    """Every preemption needs its own resume, fed exactly the victim's prompt + the tokens it had
    streamed then (ids, not only their count), before the victim's next preemption or its finish
    (B1-batch §4, B5 §3). Returns the problems found."""
    prompt = {e["arrival"]: e["prompt"] for e in trace if e["ev"] == "arrive"}
    emitted = {a: [] for a in prompt}
    bad, pending = [], {}
    awaiting = {}  # arrival -> step of its resume forward, until that step streams its token
    for e in trace:
        if e["ev"] == "preempt":
            a = e["arrival"]
            if a in pending:
                bad.append({"arrival": a, "why": "preempted again first"})
            if a in awaiting:
                bad.append({"arrival": a, "why": "preempted again before its resume forward "
                                                 "streamed a token"})
                del awaiting[a]
            if e.get("released", 0) < 1 or e["streamed"] < 1:
                bad.append({"arrival": a, "why": "no blocks or no tokens"})
            if e["generated"] != emitted.get(a) or e["streamed"] != len(e["generated"]):
                bad.append({"arrival": a, "why": "preemption record differs from the tokens "
                                                 "streamed"})
            pending[a] = list(e["generated"])
        elif e["ev"] == "tokens":
            for a, token in e["out"]:
                emitted.setdefault(a, []).append(token)
                if awaiting.get(a) == e["step"]:
                    del awaiting[a]
        elif e["ev"] == "forward":
            for a, kind, fed, ids in e["rows"]:
                if fed != len(ids):
                    bad.append({"arrival": a, "why": f"row says {fed} fed but lists {len(ids)}"})
                if kind == "resume":
                    if a not in pending:
                        bad.append({"arrival": a, "why": "resume without a preemption"})
                        continue
                    if a not in prompt:
                        # Its arrival is outside this trace (a B5 cohort slice): a carried-over
                        # request, reported, not a crash.
                        bad.append({"arrival": a, "why": "resumed without an arrival record"})
                        pending.pop(a)
                        continue
                    want = prompt[a] + pending.pop(a)
                    if ids != want:
                        bad.append({"arrival": a, "why": f"resume fed {len(ids)} ids, not its "
                                                         f"prompt + {len(want) - len(prompt[a])} "
                                                         "streamed tokens"})
                    awaiting[a] = e["step"]
        elif e["ev"] == "finish":
            a = e["arrival"]
            if a in pending:
                bad.append({"arrival": a, "why": "finished without resuming"})
                pending.pop(a)
            if a in awaiting:
                bad.append({"arrival": a, "why": "its resume forward streamed no token"})
                del awaiting[a]
    return (bad + [{"arrival": a, "why": "never resumed"} for a in pending]
            + [{"arrival": a, "why": "its resume forward streamed no token"} for a in awaiting])


def emitted_tokens(trace):
    """Each arrival's tokens, in order, as the engine streamed them (its `tokens` records)."""
    out = {}
    for e in trace:
        if e["ev"] == "tokens":
            for a, token in e["out"]:
                out.setdefault(a, []).append(token)
    return out


def send_order_problems(trace, sent):
    """`sent`: per request in send order, {"prompt_ids", "t_submit", "tokens"} (t_submit from its
    final event, None if it had none; tokens as the client read them). The engine's Done carries
    the same t_submit as its arrive record, so each stream is matched to its arrival exactly.
    Arrivals must follow the send order (B1-batch §2–§3), each arrival's prompt must be the one
    sent, and the client must have read exactly the tokens the trace says were streamed, so the
    trace's resume checks speak for the stream B1 judged."""
    by_t = {}
    for e in trace:
        if e["ev"] == "arrive":
            by_t.setdefault(e["t_submit"], []).append(e)
    emitted = emitted_tokens(trace)
    bad, arrivals = [], []
    for i, r in enumerate(sent):
        match = by_t.get(r["t_submit"], [])
        if len(match) != 1:
            bad.append(f"request {i}: {len(match)} arrive records match its t_submit")
            continue
        if match[0]["prompt"] != list(r["prompt_ids"]):
            bad.append(f"request {i}: its arrival's prompt is not the one sent")
        if emitted.get(match[0]["arrival"], []) != list(r["tokens"]):
            bad.append(f"request {i}: the client read other tokens than the trace streamed")
        arrivals.append(match[0]["arrival"])
    if arrivals != sorted(arrivals) or len(set(arrivals)) != len(arrivals):
        bad.append(f"arrival order {arrivals[:20]} does not follow the send order")
    return bad


def check(trace, sent, run, *, min_joins=G1_MIN_JOINS, full_batch=MAX_BATCH):
    """`sent`: per request in send order, {"prompt_ids", "t_submit"} (see send_order_problems).
    `run`: "G1" or "G2". `min_joins` and `full_batch` are the registered floors; only the CPU
    tests of this machinery, which are not gate runs, lower them. Returns {"requirements":
    {name: bool}, "facts": {...}, "ok": bool}."""
    arrivals = {e["arrival"]: e for e in trace if e["ev"] == "arrive"}
    forwards = [e for e in trace if e["ev"] == "forward"]
    finished = {e["arrival"]: e for e in trace if e["ev"] == "finish"}
    preempts = [e for e in trace if e["ev"] == "preempt"]

    sizes = [len(f["rows"]) for f in forwards]
    kinds = [{row[1] for row in f["rows"]} for f in forwards]
    mixed = sum(1 for k in kinds if k & {"prefill", "resume"} and "decode" in k)
    # A request joined mid-flight if the forward that first prefilled it also decoded another.
    joined, seen = set(), set()
    for f, k in zip(forwards, kinds):
        for row in f["rows"]:
            arrival, kind = row[0], row[1]
            if kind == "prefill" and arrival not in seen:
                seen.add(arrival)
                if "decode" in k:
                    joined.add(arrival)

    bad_resumes = resume_problems(trace)
    bad_order = send_order_problems(trace, sent)
    victims = {e["arrival"] for e in preempts}

    all_done = len(arrivals) == len(sent) and set(finished) == set(arrivals)
    facts = {"requests": len(arrivals), "forwards": len(forwards),
             "max_batch": max(sizes, default=0), "mixed_forwards": mixed,
             "joined_mid_flight": len(joined), "preemptions": len(preempts),
             "victims": len(victims), "bad_resumes": bad_resumes[:20],
             "send_order_problems": bad_order[:20], "finished": len(finished),
             "min_joins": min_joins, "full_batch": full_batch}
    req = {"every_request_finished": all_done,
           "streams_match_trace_in_send_order": not bad_order}
    if run == "G1":
        req |= {"forward_with_2_or_more": facts["max_batch"] >= 2,
                "mixed_prefill_decode_forward": mixed >= 1,
                f"at_least_{min_joins}_joined_mid_flight": len(joined) >= min_joins,
                "zero_preemptions": not preempts}
    elif run == "G2":
        req |= {f"forward_with_{full_batch}": facts["max_batch"] >= full_batch,
                "at_least_one_preemption": bool(preempts),
                "every_preemption_resumed_exactly": not bad_resumes,
                "every_victim_finished": victims <= set(finished)}
    else:
        raise ValueError(run)
    return {"run": run, "requirements": req, "facts": facts, "ok": all(req.values())}


def verdict(summary, coverage):
    """B1-batch §5: validity first, then correctness, then coverage. Returns
    {"verdict": "PASS"|"FAIL"|"INVALID", "reasons": [...]} with every reason that applies."""
    reasons = []
    if summary.get("invalid"):
        reasons += [f"invalid: {r}" for r in summary["invalid"]]
    if summary.get("failures"):
        reasons += [f"fail: {r}" for r in summary["failures"]]
    missed = [name for name, ok in coverage["requirements"].items() if not ok]
    reasons += [f"coverage missed: {name}" for name in missed]
    if summary.get("verdict") == "invalid":
        v = "INVALID"
    elif summary.get("verdict") == "fail":
        v = "FAIL"
    elif summary.get("verdict") != "pass":
        v, reasons = "INVALID", reasons + [f"unknown summary verdict {summary.get('verdict')!r}"]
    elif missed:
        v = "INVALID"
    else:
        v = "PASS"
    return {"verdict": v, "reasons": reasons}
