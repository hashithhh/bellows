"""B5: queue wait under preemption (bench/prereg/B5.md).

Run under scripts/measurement.py with --warmup 1 --n 5 (one row per cohort). The parent launches
one D7 party (bf16, backend `mem_efficient`) that loads the model once, serves it through the
batch engine (256 × 16-token blocks, max batch 16, prefill budget 2,048, prefix caching off) on a
loopback HTTP server, and drives 12 closed-loop clients from the same process, so client and
engine share one `perf_counter_ns` clock. After the cohorts, fresh fp32 R and O parties judge every
distinct stream (B5.md §1 stream check). `b5.json` holds the verdict; `b5-details.json` every
request, the engine trace and the per-cohort analysis. Before the GPU is used, the §1
preconditions are checked: `--g1` and `--g2` name the bf16 B1-batch result directories, whose
`verdict.json` (scripts/b1_batch_verdict.py) must say PASS at this engine commit.
"""

import argparse
import asyncio
import json
import os
import re
from pathlib import Path
import sys
import time

BLOCK_SIZE, BLOCKS, MAX_CONTEXT, MAX_BATCH, TOKEN_BUDGET = 16, 256, 2048, 16, 2048
VOCAB_SIZE = 151936
# scripts/measurement.py summarize(): the row-count error a registered early stop produces.
SHORT_SAMPLES = re.compile(r"^measurement: workload: ValueError: expected \d+ warm-up and \d+ "
                           r"measured rows, got \d+ total$")
CLIENTS, REQUESTS_PER_CLIENT = 12, 4
EVEN = (" hello" * 256, (23811,) * 256, 256)   # text, pinned ids, max_new_tokens
ODD = (" hello" * 512, (23811,) * 512, 64)
WARMUP, N = 1, 5
DEADLINE_S = 180
EPSILON = 1.9  # docs/prereg/B1.md §6, the registered bf16 ε


def workload(client):
    return EVEN if client % 2 == 0 else ODD


# --- client -------------------------------------------------------------------------------------


async def one_request(base_url, client, k, harness, http=None):
    """One request; returns its record. Never raises: every failure is kept as evidence. The
    stream is held to the server contract exactly as B1 holds it (`harness.parse_record`).
    The 180 s of §4 runs from send to EOF: client setup happens before the send time is taken
    (`http` is the cohort's shared client), and EOF is taken before the response is closed."""
    import httpx

    if http is None:
        async with httpx.AsyncClient(base_url=base_url, timeout=DEADLINE_S) as own:
            return await one_request(base_url, client, k, harness, own)
    text, ids, n = workload(client)
    payload = {"prompt": text, "max_new_tokens": n, "ignore_eos": True}
    rec = {"client": client, "k": k, "max_new_tokens": n, "tokens": [], "final": None,
           "problem": None, "t_send_ns": None, "t_eof_ns": None}
    wire = {"status": None, "content_type": None, "body": b"", "problem": None}
    loop = asyncio.get_running_loop()
    request = http.build_request("POST", "/generate", json=payload)
    response = None
    rec["t_send_ns"] = time.perf_counter_ns()
    try:
        async with asyncio.timeout_at(loop.time() + DEADLINE_S):
            response = await http.send(request, stream=True)
            wire["status"] = response.status_code
            wire["content_type"] = response.headers.get("content-type")
            # The transport's own byte stream, not aiter_raw(): aiter_raw() closes the response
            # before its loop ends, which would put cleanup inside the 180 s and before EOF.
            async for chunk in response.stream:
                wire["body"] += chunk
                if len(wire["body"]) > harness.MAX_BODY_BYTES:
                    wire["problem"] = "the response passed the harness's limit"
                    break
            rec["t_eof_ns"] = time.perf_counter_ns()
    except Exception as error:  # noqa: BLE001
        wire["problem"] = f"{type(error).__name__}: {error}"
    finally:
        if response is not None:
            try:
                async with asyncio.timeout(10):  # cleanup, outside the measured interval
                    await response.aclose()
            except Exception:  # noqa: BLE001, S110
                pass
    if rec["t_eof_ns"] is None:
        rec["t_eof_ns"] = time.perf_counter_ns()
    try:
        rec["tokens"], rec["final"] = harness.parse_record(wire, VOCAB_SIZE, n)
    except harness.Malformed as error:
        rec["problem"] = str(error)
    final = rec["final"] or {}
    rec["valid"] = (rec["problem"] is None and len(rec["tokens"]) == n
                    and final.get("reason") == "length" and final.get("error") is None
                    and rec["t_eof_ns"] - rec["t_send_ns"] <= DEADLINE_S * 1e9)
    # Only a final event can return the prompt ids: a missing one is a broken chain (§5, FAIL),
    # not a tokenisation mismatch (§4, INVALID).
    rec["prompt_ids_ok"] = None if rec["final"] is None else final["prompt_token_ids"] == list(ids)
    return rec


async def cohort(base_url, harness):
    import httpx

    async def client(c):
        records = []
        async with httpx.AsyncClient(base_url=base_url, timeout=DEADLINE_S) as http:
            for k in range(REQUESTS_PER_CLIENT):
                records.append(await one_request(base_url, c, k, harness, http))
                if not records[-1]["valid"] or records[-1]["prompt_ids_ok"] is not True:
                    break  # §3: a client sends its next request only after a valid EOF
        return records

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
    resumed = set()
    for e in trace:
        if e["ev"] == "preempt":
            if e["arrival"] not in arrive:
                # A request carried over from an earlier cohort: a lost request (§5).
                failures.append(f"arrival {e['arrival']} from an earlier cohort ran in this one")
                continue
            open_at[e["arrival"]] = e["t_ns"]
        elif e["ev"] == "forward":
            for row in e["rows"]:
                a, kind = row[0], row[1]
                if a not in arrive:
                    failures.append(f"arrival {a} from an earlier cohort ran in this one")
                    continue
                if kind == "resume":
                    resumed.add(a)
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
    from scripts.b1_batch_coverage import emitted_tokens

    emitted = emitted_tokens(trace)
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
        if emitted.get(a, []) != r["tokens"]:
            failures.append(f"request {r['client']}.{r['k']}: the client read other tokens than "
                            "the trace streamed")
    if matched != set(arrive):
        failures.append(f"{len(set(arrive) - matched)} arrivals match no client stream")
    bad = [(r["client"], r["k"], r["problem"]) for r in requests if not r["valid"]]
    failures += [f"request {c}.{k} not valid within {DEADLINE_S} s: {p}" for c, k, p in bad]
    all_intervals = [x for xs in intervals.values() for x in xs]
    return {
        "failures": failures,
        "prompt_ids_ok": all(r["prompt_ids_ok"] is not False for r in requests),
        "preemptions": len(preempts),
        # §3 asks for at least one victim that had streamed a token, resumed and finished; a
        # victim that went wrong is a failure above, not a reason to call the policy untested.
        "preemption_exercised": any(e["streamed"] >= 1 and e["arrival"] in resumed
                                    and finish.get(e["arrival"], {}).get("reason") == "length"
                                    for e in preempts),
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
    from scripts import b1_run_support as support
    from scripts.b1_gpu import EOS_IDS, Codec

    harness = support.load_harness()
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
    cohorts, stopped = [], None
    try:
        gc.collect()
        gc.freeze()
        for c in range(WARMUP + N):
            # Work left over means a request was lost in the engine: a policy failure (§5), not
            # a reason to abandon the attempt, so it is recorded and the campaign goes on.
            leftover = engine.scheduler.has_work() or pool.allocator.num_free != BLOCKS
            start = len(engine.trace)
            requests = asyncio.run(cohort(url, harness))
            time.sleep(0.2)  # the last finish record lands before Done reaches the client
            trace = engine.trace[start:]
            result = analyze(trace, requests)
            if leftover:
                result["failures"].append(f"cohort {c} did not start empty: work was left in the "
                                          "engine (§3, §5)")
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
                stopped = f"cohort {c} exercised no preemption (§3)"
                break  # §3: the policy went untested; stop the campaign
            if not result["prompt_ids_ok"]:
                stopped = f"cohort {c} returned prompt ids that differ from the pinned ids (§4)"
                break  # §4: the attempt is invalid before scoring
            # A failed request does not stop the campaign: §3 stops only an untested policy, and
            # the registered sample count must stay complete for the FAIL to be recorded.
    finally:
        server.should_exit = True
        thread.join(30)
        sock.close()
        engine.stop()
        Path(config["details"]).write_text(json.dumps({"cohorts": cohorts, "stopped": stopped}))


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
            if not r["valid"]:
                continue  # an invalid stream already fails §5; only whole streams are judged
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
    failing, broken = [], []
    for i, row in enumerate(rows):
        for c in ("e_by_r", "e_by_o", "r_by_o"):
            if c not in row:
                continue
            if row[c]["divergences"] or row[c]["incomplete"]:
                failing.append((i, c))
            # B1's rules: a non-finite step from O is a broken oracle (INVALID); from R it fails.
            if row[c]["nonfinite_steps"]:
                (failing if c == "e_by_r" else broken).append((i, c))
            row[c].pop("per_step")
    return {"distinct_streams": len(cases), "rows": rows, "failing": failing, "invalid": broken,
            "pass": not failing and not broken}


# --- driver -------------------------------------------------------------------------------------


def provisional_want(verdict):
    """The provisional verdict a final PASS may rest on: PASS, or under ADR-018 the FAIL it
    replaced (the finalizer records how many §8 identity failures it replaced)."""
    replaced = (verdict.get("adr018") or {}).get("identity_failures_replaced")
    return "FAIL" if replaced and verdict.get("provisional") == "FAIL" else "PASS"


def precondition_problems(root, model_dir, g1, g2):
    """B5 §1: both bf16 B1-batch runs PASS (their final verdict.json) at this engine commit and the
    matching settings, and the model is the pinned one. Checked before the GPU is used."""
    import subprocess

    from scripts import b1_run_support as support
    from scripts.b1_gpu import BATCH_MAX, BATCH_TOKEN_BUDGET, input_problems

    problems = [f"model: {p}" for p in input_problems(model_dir)]
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    for name, run_dir, sending in (("G1", g1, "staggered"), ("G2", g2, "all")):
        try:
            verdict = support.read_json(run_dir / "verdict.json")
            b1 = support.read_json(run_dir / "b1.json")
            summary = support.read_json(run_dir / "summary.json")
        except (OSError, ValueError) as error:
            problems.append(f"{name}: no readable result in {run_dir}: {error}")
            continue
        from scripts.b1_batch_verdict import file_sha256, measurement_problems
        from scripts.b1_gpu import BATCH_POOLS

        problems += [f"{name}: {p}" for p in measurement_problems(summary, "bf16")]
        judged = verdict.get("inputs_sha256") or {}
        want = {"verdict": ("PASS", verdict.get("verdict")),
                # Under ADR-018 a provisional FAIL (§8 identity only) can finalize to PASS.
                "provisional verdict": (provisional_want(verdict), verdict.get("provisional")),
                "b1.json batch verdict": (provisional_want(verdict),
                                          (b1.get("batch_verdict") or {}).get("verdict")),
                # The final verdict judged exactly these files, not another attempt's.
                "judged b1.json": (file_sha256(run_dir / "b1.json"), judged.get("b1.json")),
                "judged summary.json": (file_sha256(run_dir / "summary.json"),
                                        judged.get("summary.json")),
                "same attempt": (summary.get("git_sha"), verdict.get("git_sha")),
                "pool": (BATCH_POOLS[sending], (b1.get("kv_cache") or {}).get("blocks")),
                "run": (name, verdict.get("coverage_run")),
                "tier": ("bf16", b1.get("tier")),
                "backend": ("mem_efficient", b1.get("e_backend")),
                "sending": (sending, (b1.get("batch") or {}).get("sending")),
                "max batch": (BATCH_MAX, (b1.get("batch") or {}).get("max_batch")),
                "budget": (BATCH_TOKEN_BUDGET, (b1.get("batch") or {}).get("token_budget")),
                "block size": (BLOCK_SIZE, (b1.get("kv_cache") or {}).get("block_size")),
                "prefix cache": (False, (b1.get("kv_cache") or {}).get("prefix_cache")),
                "engine commit": (head, summary.get("git_sha")),
                "clean tree": (False, summary.get("git_dirty"))}
        problems += [f"{name}: {k} is {got!r}, needs {need!r}"
                     for k, (need, got) in want.items() if got != need]
    return problems


def run(args):
    from scripts import b1_run_support as support

    root = Path(__file__).resolve().parents[1]
    preconditions = precondition_problems(root, args.model_dir, args.g1, args.g2)
    if preconditions:
        raise ValueError(f"B5 §1 preconditions not met: {preconditions}")
    samples = Path(os.environ["BELLOWS_SAMPLES"])  # set by scripts/measurement.py
    run_dir = samples.parent
    work = run_dir / "work"
    work.mkdir()
    config = work / "b5.json"
    # Not details.json: measurement.py copies that file into summary.json, and traces are large.
    details = run_dir / "b5-details.json"
    config.write_text(json.dumps({"model_dir": str(args.model_dir), "samples": str(samples),
                                  "details": str(details)}))
    evidence = run_dir / "parties" / "B5"
    process = support.launch_party(root, "bench.b5:party_entry", [str(config)], evidence=evidence,
                                   backend="mem_efficient", dtype="bf16", cuda_visible_devices="0")
    support.finish_party(process, evidence, backend="mem_efficient", dtype="bf16")
    record = json.loads(details.read_text())
    result = judge_campaign(record, lambda cohorts: stream_check(run_dir, work, args.model_dir,
                                                                 cohorts))
    result["preconditions"] = {"g1": str(args.g1), "g2": str(args.g2), "met": True}
    support.write_json(run_dir / "b5.json", result)
    print(json.dumps({k: result[k] for k in ("verdict", "problems", "cohort_max_wait_ms",
                                             "preemptions")}, indent=1))


def judge_campaign(record, check_streams):
    """B5 §3–§5 over the party's record: validity first, then failures, then the stream check.
    `check_streams(cohorts)` judges every valid distinct stream (§1)."""
    cohorts, stopped = record["cohorts"], record.get("stopped")
    measured = [c for c in cohorts if not c["warmup"]]
    problems = []
    if stopped:
        problems.append(f"campaign stopped: {stopped}")
    if len(cohorts) != WARMUP + N:
        problems.append(f"{len(cohorts)} cohorts, registered {WARMUP + N}")
    unexercised = [c["cohort"] for c in cohorts if not c["analysis"]["preemption_exercised"]]
    if unexercised:
        problems.append(f"cohorts {unexercised} exercised no preemption (§3)")
    if not all(c["analysis"]["prompt_ids_ok"] for c in cohorts):
        problems.append("returned prompt_token_ids differ from the pinned ids (§4)")
    # Warm-up failures count too: a broken request is a broken request.
    failures = [f"cohort {c['cohort']}: {f}" for c in cohorts for f in c["analysis"]["failures"]]
    # A policy failure that was observed stands even if a later cohort went untested; only a
    # prompt-id mismatch (§4: invalid before scoring) puts the attempt before any scoring, so
    # the judges never run on it.
    ids_ok = all(c["analysis"]["prompt_ids_ok"] for c in cohorts)
    check = (check_streams(cohorts) if ids_ok
             else {"pass": False, "skipped": "prompt ids differ from the pinned ids (§4)"})
    # Policy failures do not depend on the judges, so they stand even if O broke; a stream
    # divergence counts only when both judges were valid.
    if check.get("invalid"):
        problems.append(f"oracle O gave non-finite logits at {check['invalid'][:10]} (B1 rules)")
    verdict = ("INVALID" if not ids_ok else "FAIL" if failures
               else "INVALID" if check.get("invalid") else "FAIL" if not check["pass"]
               else "INVALID" if problems else "BOUNDED ON THIS WORKLOAD")
    # Provisional until `finalize` adds the measurement wrapper's validity record.
    return {"verdict": verdict, "provisional": True, "stopped": stopped, "problems": problems,
            "failures": failures[:50],
            "stream_check": check,
            "cohort_max_wait_ms": [c["analysis"]["max_wait_ms"] for c in measured],
            "preemptions": [c["analysis"]["preemptions"] for c in cohorts],
            "longest": [c["analysis"]["longest"] for c in measured]}


def finalize(run_dir):
    """B5's verdict once the measurement wrapper has written summary.json: an invalid measurement
    record makes the run INVALID whatever the workload found. Writes verdict.json."""
    from scripts import b1_run_support as support

    from scripts.b1_batch_verdict import REGISTERED, gpu_problems

    # The wrapper's record first: when a start check fails it never launches B5, so b5.json may
    # be absent, and the attempt is still given its INVALID verdict with the recorded reasons.
    try:
        summary = support.read_json(run_dir / "summary.json")
    except (OSError, ValueError) as error:
        summary = {}
        invalid = [f"no readable summary.json: {error}"]
    else:
        invalid = []
    if summary.get("valid") is not True or summary.get("invalid_reasons") != [] \
            or not summary.get("git_sha"):
        invalid.append("no valid measurement record (summary.json invalid or incomplete)")
    invalid += [f"measurement: {r}" for r in summary.get("invalid_reasons") or []]
    if summary.get("git_dirty") is not False:
        invalid.append("the measured tree was dirty or not recorded")
    want = {"preregistration_file": "bench/prereg/B5.md", "dtype": "bf16",
            **{k: REGISTERED[k] for k in ("model_id", "model_revision",
                                          "expected_power_limit_w")}}
    for key, need in want.items():
        got = summary.get(key)
        same = (str(got).endswith(need) if key == "preregistration_file"
                else isinstance(got, (int, float)) and float(got) == need
                if isinstance(need, float) else got == need)
        if not same:
            invalid.append(f"measurement {key} is {got!r}, registered {need!r}")
    invalid += gpu_problems(summary)
    try:
        b5 = support.read_json(run_dir / "b5.json")
    except (OSError, ValueError) as error:
        b5 = {}
        invalid.append(f"no readable b5.json (the workload did not finish): {error}")
    if b5.get("verdict") == "FAIL" and b5.get("stopped"):
        # The registered stop (§3) leaves fewer sample rows than the wrapper expects. That short
        # file is the stop's own consequence, so it does not erase a FAIL observed before it;
        # every other measurement problem still makes the attempt INVALID.
        short = [r for r in invalid if SHORT_SAMPLES.search(r)]
        if len(short) == 1 and len([r for r in invalid if r.startswith("measurement: ")]) == 1:
            invalid = [r for r in invalid if r != short[0]
                       and r != "no valid measurement record (summary.json invalid or incomplete)"]
    if not b5.get("provisional"):
        invalid.append("b5.json has no provisional verdict")
    result = {"verdict": "INVALID" if invalid else b5["verdict"],
              "reasons": invalid + b5.get("problems", []) + b5.get("failures", []),
              "provisional": b5.get("verdict"), "git_sha": summary.get("git_sha")}
    support.write_json(run_dir / "verdict.json", result)
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["finalize"]:
        print(json.dumps(finalize(Path(argv[1])), indent=1))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--g1", type=Path, required=True,
                        help="result directory of the bf16 B1-batch G1 run (B5 §1)")
    parser.add_argument("--g2", type=Path, required=True,
                        help="result directory of the bf16 B1-batch G2 run (B5 §1)")
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
