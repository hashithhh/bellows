"""B5: queue wait under preemption (bench/prereg/B5.md).

Run under scripts/measurement.py with --warmup 1 --n 5 (one row per cohort). The parent launches
one D7 party (bf16, backend `mem_efficient`) that loads the model once, serves it through the
batch engine (256 × 16-token blocks, max batch 16, prefill budget 2,048, prefix caching off) on a
loopback HTTP server, and drives 12 closed-loop clients from the same process, so client and
engine share one `perf_counter_ns` clock. After the cohorts, fresh fp32 R and O parties judge every
distinct stream (B5.md §1 stream check). `b5.json` holds the verdict; `details.json` every
request, the engine trace and the per-cohort analysis.
"""

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import time

BLOCK_SIZE, BLOCKS, MAX_CONTEXT, MAX_BATCH, TOKEN_BUDGET = 16, 256, 2048, 16, 2048
CLIENTS, REQUESTS_PER_CLIENT = 12, 4
EVEN = (" hello" * 256, (23811,) * 256, 256)   # text, pinned ids, max_new_tokens
ODD = (" hello" * 512, (23811,) * 512, 64)
WARMUP, N = 1, 5
DEADLINE_S = 180
EPSILON = 1.9  # docs/prereg/B1.md §6, the registered bf16 ε


def workload(client):
    return EVEN if client % 2 == 0 else ODD


# --- client -------------------------------------------------------------------------------------


async def one_request(base_url, client, k):
    """One request; returns its record. Never raises: every failure is kept as evidence."""
    import httpx

    from bench.load import events

    text, ids, n = workload(client)
    rec = {"client": client, "k": k, "max_new_tokens": n, "tokens": [], "final": None,
           "problem": None, "t_send_ns": time.perf_counter_ns(), "t_eof_ns": None}
    try:
        async with asyncio.timeout(DEADLINE_S):
            async with httpx.AsyncClient(base_url=base_url, timeout=DEADLINE_S) as http:
                payload = {"prompt": text, "max_new_tokens": n, "ignore_eos": True}
                async with http.stream("POST", "/generate", json=payload) as response:
                    if response.status_code != 200:
                        raise RuntimeError(f"HTTP {response.status_code}")
                    async for event, _ in events(response):
                        if "done" in event:
                            rec["final"] = event
                        else:
                            rec["tokens"].append(event["token_id"])
    except Exception as error:  # noqa: BLE001
        rec["problem"] = f"{type(error).__name__}: {error}"
    rec["t_eof_ns"] = time.perf_counter_ns()
    final = rec["final"] or {}
    rec["valid"] = (rec["problem"] is None and len(rec["tokens"]) == n
                    and final.get("reason") == "length" and final.get("num_tokens") == n
                    and rec["t_eof_ns"] - rec["t_send_ns"] <= DEADLINE_S * 1e9)
    rec["prompt_ids_ok"] = final.get("prompt_token_ids") == list(ids)
    return rec


async def cohort(base_url):
    async def client(c):
        return [await one_request(base_url, c, k) for k in range(REQUESTS_PER_CLIENT)]

    per_client = await asyncio.gather(*(client(c) for c in range(CLIENTS)))
    return [r for rs in per_client for r in rs]


# --- analysis (pure) ----------------------------------------------------------------------------


def blocks_for(tokens):
    return -(-tokens // BLOCK_SIZE)


def analyze(trace, requests):
    """B5.md §3–§5 for one cohort: the engine trace slice and the client records."""
    from scripts.b1_batch_coverage import resume_problems

    arrive = {e["arrival"]: e for e in trace if e["ev"] == "arrive"}
    finish = {e["arrival"]: e for e in trace if e["ev"] == "finish"}
    # Waiting intervals: from submit or a preemption to the forward that (re)prefills it.
    open_at = {a: e["t_submit_ns"] for a, e in arrive.items()}
    intervals = {a: [] for a in arrive}
    failures = []
    for e in trace:
        if e["ev"] == "preempt":
            open_at[e["arrival"]] = e["t_ns"]
        elif e["ev"] == "forward":
            for row in e["rows"]:
                a, kind = row[0], row[1]
                if kind in ("prefill", "resume"):
                    if a not in open_at:
                        failures.append(f"arrival {a} prefilled while not waiting")
                        continue
                    intervals[a].append((e["t_ns"] - open_at.pop(a)) / 1e6)
        elif e["ev"] == "decision":
            k = len(e["admitted"])
            if e["admitted"] != e["waiting"][:k]:
                failures.append(f"decision admitted {e['admitted']} out of order "
                                f"(queue {e['waiting'][:k + 3]})")
            st = e["at_stop"]
            if st["head"] is not None and not e["preempted"]:
                eligible = (st["running_count"] < MAX_BATCH
                            and st["head_tokens"] <= st["budget_left"]
                            and blocks_for(st["head_tokens"] + 1) <= st["free_blocks"])
                if eligible:
                    failures.append(f"head {st['head']} passed over while eligible: {st}")
    failures += [f"arrival {a} still waiting at the end" for a in open_at]
    preempts = [e for e in trace if e["ev"] == "preempt"]
    resumes = resume_problems(trace)
    failures += [f"resume: {p}" for p in resumes]
    # The full chain per request: send, submit, Done, valid EOF within 180 s (§5). Each client
    # stream is matched to its arrival by t_submit: the engine's Done carries the same value as
    # its arrive record (one clock read), so the match is exact, not by timing.
    if len(requests) != CLIENTS * REQUESTS_PER_CLIENT:
        failures.append(f"{len(requests)} client records")
    if len(arrive) != len(requests) or set(finish) != set(arrive):
        failures.append(f"{len(requests)} sends, {len(arrive)} submits, {len(finish)} Done")
    by_t = {}
    for a, e in arrive.items():
        by_t.setdefault(e["t_submit"], []).append(a)
    matched = set()
    for r in requests:
        t = (r["final"] or {}).get("timing", {}).get("t_submit")
        hits = by_t.get(t, [])
        if len(hits) != 1:
            failures.append(f"request {r['client']}.{r['k']}: {len(hits)} arrivals match it")
            continue
        a = hits[0]
        matched.add(a)
        r["arrival"] = a
        if not r["t_send_ns"] <= arrive[a]["t_submit_ns"] <= r["t_eof_ns"]:
            failures.append(f"request {r['client']}.{r['k']}: submit outside its send..EOF")
        if a in finish and finish[a]["tokens"] != len(r["tokens"]):
            failures.append(f"request {r['client']}.{r['k']}: Done after {finish[a]['tokens']} "
                            f"tokens, client read {len(r['tokens'])}")
    if matched != set(arrive):
        failures.append(f"{len(set(arrive) - matched)} arrivals match no client stream")
    bad = [(r["client"], r["k"], r["problem"]) for r in requests if not r["valid"]]
    failures += [f"request {c}.{k} not valid within {DEADLINE_S} s: {p}" for c, k, p in bad]
    all_intervals = [x for xs in intervals.values() for x in xs]
    return {
        "failures": failures,
        "prompt_ids_ok": all(r["prompt_ids_ok"] for r in requests),
        "preemptions": len(preempts),
        "preemption_exercised": bool(preempts) and not resumes
        and {e["arrival"] for e in preempts} <= set(finish),
        "max_wait_ms": max(all_intervals, default=0.0),
        "intervals_ms": all_intervals,
        "request_total_wait_ms": [sum(xs) for xs in intervals.values()],
        "longest": max(((x, a) for a, xs in intervals.items() for x in xs), default=None),
    }


# --- party: engine, server, clients -------------------------------------------------------------


def party_entry(arguments):
    import gc

    import torch

    from bench.b9 import serve
    from bellows.batch_engine import BatchEngine
    from bellows.kv.allocator import KVPool
    from bellows.model import qwen3
    from scripts.b1_gpu import EOS_IDS, Codec

    config = json.loads(Path(arguments[0]).read_text())
    codec = Codec(config["model_dir"])
    for text, ids, _ in (EVEN, ODD):
        if tuple(codec.encode(text)) != ids:
            raise RuntimeError("B5 prompts do not tokenise as registered (§3)")
    model = qwen3.load(config["model_dir"], dtype=torch.bfloat16, device="cuda")
    pool = KVPool(model.config, BLOCKS, block_size=BLOCK_SIZE, dtype=model.dtype, device="cuda")
    engine = BatchEngine(model, max_len=MAX_CONTEXT, eos_ids=set(EOS_IDS), kv_pool=pool,
                         max_batch=MAX_BATCH, token_budget=TOKEN_BUDGET, trace=True)
    engine.start()
    url, server, thread, sock = serve(engine, codec)
    cohorts = []
    try:
        gc.collect()
        gc.freeze()
        for c in range(WARMUP + N):
            if engine.scheduler.has_work() or pool.allocator.num_free != BLOCKS:
                raise RuntimeError(f"cohort {c} would not start empty (§3)")
            start = len(engine.trace)
            requests = asyncio.run(cohort(url))
            time.sleep(0.2)  # the last finish record lands before Done reaches the client
            trace = engine.trace[start:]
            result = analyze(trace, requests)
            cohorts.append({"cohort": c, "warmup": c < WARMUP, "requests": requests,
                            "trace": trace, "analysis": result})
            with open(config["samples"], "a", encoding="utf-8") as out:
                out.write(json.dumps({"warmup": c < WARMUP, "metrics": {
                    "max_wait_ms": result["max_wait_ms"],
                    "wait_interval_ms": result["intervals_ms"] or [0.0],
                    "request_total_wait_ms": result["request_total_wait_ms"] or [0.0],
                    "preemptions": result["preemptions"],
                }}) + "\n")
            if not result["preemption_exercised"]:
                break  # §3: the policy went untested; stop the campaign
    finally:
        server.should_exit = True
        thread.join(30)
        sock.close()
        engine.stop()
        Path(config["details"]).write_text(json.dumps({"cohorts": cohorts}))


# --- parties: stream check (§1) -----------------------------------------------------------------


def judge_entry(arguments):
    """R (reference, fp32) or O (transformers fp32 eager): score each distinct stream on its own
    prefix; R also gives its own greedy continuation of each prompt for R-by-O."""
    import torch

    import harness
    from scripts import b1_calibrate as cal
    from scripts import b1_run_support as support
    from scripts.b1_gpu import steps_json

    config = json.loads(Path(arguments[0]).read_text())
    if config["party"] == "R":
        from bellows import reference
        from bellows.model import qwen3

        model = qwen3.load(config["model_dir"], dtype=torch.float32, device="cuda")
        judge = harness.reference_judge(reference, model)
    else:
        model = cal.load_model(config | {"device": "cuda"}, "float32", "eager")
        judge = harness.logits_judge(harness.oracle_last_logits(model))
    out = {"scores": [], "greedy": []}
    for case in config["cases"]:
        out["scores"].append({"prompt_ids": case["prompt_ids"], "continuation": case["tokens"],
                              "steps": steps_json(judge(case["prompt_ids"], case["tokens"]))})
    if config["party"] == "R":
        for ids, n in config["prompts"]:
            out["greedy"].append({"prompt_ids": ids,
                                  "tokens": list(reference.greedy(model, ids, n))})
    torch.cuda.synchronize()
    Path(config["out"]).write_text(support.encode_json(out))


def stream_check(run_dir, work, model_dir, cohorts):
    from scripts import b1_run_support as support
    from scripts.b1_gpu import stored_judge

    harness = support.load_harness()
    distinct = {}
    for c in cohorts:
        for r in c["requests"]:
            ids = list(workload(r["client"])[1])
            distinct.setdefault((tuple(ids), tuple(r["tokens"])), None)
    cases = [{"prompt_ids": list(i), "tokens": list(t)} for i, t in distinct]
    prompts = [[list(EVEN[1]), EVEN[2]], [list(ODD[1]), ODD[2]]]
    root = Path(__file__).resolve().parents[1]
    outs = {}
    for name in ("R", "O"):
        cfg = work / f"judge-{name}.json"
        # O also scores R's own greedy continuations (R judged by O, strict).
        cases_for = cases if name == "R" else cases + [
            {"prompt_ids": g["prompt_ids"], "tokens": g["tokens"]} for g in outs["R"]["greedy"]]
        cfg.write_text(json.dumps({"party": name, "model_dir": str(model_dir), "cases": cases_for,
                                   "prompts": prompts, "out": str(work / f"judge-{name}-out.json")}))
        evidence = run_dir / "parties" / f"judge-{name}"
        process = support.launch_party(root, "bench.b5:judge_entry", [str(cfg)],
                                       evidence=evidence, backend="math", dtype="fp32",
                                       cuda_visible_devices="0")
        support.finish_party(process, evidence, backend="math", dtype="fp32")
        outs[name] = support.read_json(work / f"judge-{name}-out.json")
    r_score, o_score = stored_judge(outs["R"]["scores"]), stored_judge(outs["O"]["scores"])
    rows = []
    for case in cases:
        ids, toks = case["prompt_ids"], case["tokens"]
        row = {"prompt_len": len(ids), "tokens": len(toks),
               "e_by_r": harness.compare(r_score(ids, toks), EPSILON, toks),
               "e_by_o": harness.compare(o_score(ids, toks), EPSILON, toks)}
        rows.append(row)
    for g in outs["R"]["greedy"]:
        rows.append({"r_by_o": harness.compare(o_score(g["prompt_ids"], g["tokens"]), None,
                                               g["tokens"]), "prompt_len": len(g["prompt_ids"])})
    failing = []
    for i, row in enumerate(rows):
        for c in ("e_by_r", "e_by_o", "r_by_o"):
            if c in row and (row[c]["divergences"] or row[c]["incomplete"]
                             or row[c]["nonfinite_steps"]):
                failing.append((i, c))
            if c in row:
                row[c].pop("per_step")
    return {"distinct_streams": len(cases), "rows": rows, "failing": failing,
            "pass": not failing}


# --- driver -------------------------------------------------------------------------------------


def run(args):
    from scripts import b1_run_support as support

    samples = Path(os.environ["BELLOWS_SAMPLES"])  # set by scripts/measurement.py
    run_dir = samples.parent
    work = run_dir / "work"
    work.mkdir()
    config = work / "b5.json"
    details = run_dir / "details.json"
    config.write_text(json.dumps({"model_dir": str(args.model_dir), "samples": str(samples),
                                  "details": str(details)}))
    root = Path(__file__).resolve().parents[1]
    evidence = run_dir / "parties" / "B5"
    process = support.launch_party(root, "bench.b5:party_entry", [str(config)], evidence=evidence,
                                   backend="mem_efficient", dtype="bf16", cuda_visible_devices="0")
    support.finish_party(process, evidence, backend="mem_efficient", dtype="bf16")
    cohorts = json.loads(details.read_text())["cohorts"]
    measured = [c for c in cohorts if not c["warmup"]]
    problems = []
    if len(cohorts) != WARMUP + N:
        problems.append(f"campaign stopped after cohort {len(cohorts) - 1}: no exercised "
                        "preemption (§3)")
    if not all(c["analysis"]["prompt_ids_ok"] for c in cohorts):
        problems.append("returned prompt_token_ids differ from the pinned ids (§4): invalid")
    failures = [f for c in measured for f in c["analysis"]["failures"]]
    check = stream_check(run_dir, work, args.model_dir, cohorts)
    verdict = ("INVALID" if problems else "FAIL" if failures or not check["pass"]
               else "BOUNDED ON THIS WORKLOAD")
    result = {"verdict": verdict, "problems": problems, "failures": failures[:50],
              "stream_check": check,
              "cohort_max_wait_ms": [c["analysis"]["max_wait_ms"] for c in measured],
              "preemptions": [c["analysis"]["preemptions"] for c in cohorts],
              "longest": [c["analysis"]["longest"] for c in measured]}
    support.write_json(run_dir / "b5.json", result)
    print(json.dumps({k: result[k] for k in ("verdict", "problems", "cohort_max_wait_ms",
                                             "preemptions")}, indent=1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
