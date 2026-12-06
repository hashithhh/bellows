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


def check(trace, prompts, run):
    """`prompts`: each request's prompt ids in send order (len = requests sent). `run`: "G1" or
    "G2". Returns {"requirements": {name: bool}, "facts": {...}, "ok": bool}."""
    arrivals = {e["arrival"]: e for e in trace if e["ev"] == "arrive"}
    forwards = [e for e in trace if e["ev"] == "forward"]
    finished = {e["arrival"]: e for e in trace if e["ev"] == "finish"}
    preempts = [e for e in trace if e["ev"] == "preempt"]

    sizes = [len(f["rows"]) for f in forwards]
    mixed = sum(1 for f in forwards
                if {k for _, k, _ in f["rows"]} & {"prefill", "resume"}
                and any(k == "decode" for _, k, _ in f["rows"]))
    # A request joined mid-flight if the forward that first prefilled it also decoded another.
    joined = set()
    seen = set()
    for f in forwards:
        decoding = any(k == "decode" for _, k, _ in f["rows"])
        for arrival, kind, _ in f["rows"]:
            if kind == "prefill" and arrival not in seen:
                seen.add(arrival)
                if decoding:
                    joined.add(arrival)

    # Every preemption needs its own resume (fed = prompt + streamed then) before the victim's
    # next preemption or its finish, and the victim must finish.
    bad_resumes, pending = [], {}
    for e in trace:
        if e["ev"] == "preempt":
            if e["arrival"] in pending:
                bad_resumes.append({"arrival": e["arrival"], "why": "preempted again first"})
            if e.get("released", 0) < 1 or e["streamed"] < 1:
                bad_resumes.append({"arrival": e["arrival"], "why": "no blocks or no tokens"})
            pending[e["arrival"]] = e["streamed"]
        elif e["ev"] == "forward":
            for arrival, kind, fed in e["rows"]:
                if kind == "resume":
                    want = arrivals[arrival]["prompt_len"] + pending.pop(arrival, -10**9)
                    if fed != want:
                        bad_resumes.append({"arrival": arrival, "why": f"fed {fed}, want {want}"})
        elif e["ev"] == "finish" and e["arrival"] in pending:
            bad_resumes.append({"arrival": e["arrival"], "why": "finished without resuming"})
    bad_resumes += [{"arrival": a, "why": "never resumed"} for a in pending]
    victims = {e["arrival"] for e in preempts}

    all_done = len(arrivals) == len(prompts) and set(finished) == set(arrivals)
    prompt_lens_ok = sorted(e["prompt_len"] for e in arrivals.values()) == sorted(map(len, prompts))
    facts = {"requests": len(arrivals), "forwards": len(forwards),
             "max_batch": max(sizes, default=0), "mixed_forwards": mixed,
             "joined_mid_flight": len(joined), "preemptions": len(preempts),
             "victims": len(victims), "bad_resumes": bad_resumes[:20],
             "finished": len(finished)}
    req = {"every_request_finished": all_done, "prompt_lengths_match": prompt_lens_ok}
    if run == "G1":
        req |= {"forward_with_2_or_more": facts["max_batch"] >= 2,
                "mixed_prefill_decode_forward": mixed >= 1,
                f"at_least_{G1_MIN_JOINS}_joined_mid_flight": len(joined) >= G1_MIN_JOINS,
                "zero_preemptions": not preempts}
    elif run == "G2":
        req |= {f"forward_with_{MAX_BATCH}": facts["max_batch"] >= MAX_BATCH,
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
