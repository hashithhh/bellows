"""B1 at batch 1 on the GPU (docs/prereg/B1.md; Phase 1 step 1.5), both tiers.

Six GB cannot hold E, R and O at once (in fp32 each is about 3 GB), so the parties (§3) run one
after another, each a fresh D7 party through scripts/b1_run_support.py:

1. E, party `E`: Bellows' engine and server (`serve_entry`). The driver sends every gate prompt
   twice (ignore_eos true and false), recording each response's status, content type and exact
   body bytes, under a per-read timeout and a whole-request deadline. Then it asks the server to
   stop; the entry returns only after uvicorn and the engine thread have stopped, and run_party
   takes the end read-back (§5 D7 item 2).
2. R, party `R` (fp32, `math`): `reference.greedy` for R's own continuation, and `reference.score`
   of E's stream (prefix-conditioned, §4).
3. O, party `O` (fp32, eager): O's scores of E's stream and of R's continuation.
4. The driver serves E's recorded bytes from a local replay server and calls `harness.run_b1`
   with judges that return the stored scores. So every check the harness makes on a live stream
   runs on the bytes E sent, and the verdict comes from the same code as the CPU test.

Run under scripts/measurement.py (lock, 60 W, nvidia-powerd, AC, idle checks), on a clean
checkout. `finalize` is not needed: the driver writes `b1.json` in the run directory itself.
"""

import argparse
import asyncio
import base64
import json
import math
import os
from pathlib import Path
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from scripts import b1_calibrate as cal
from scripts import b1_run_support as support

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "docs/prereg/b1/gate.jsonl"
GATE_SHA256 = "7d7909211e4ce7c4de70ed397e7b1b13c444e15766f109cd0bed71ff002a2621"
EOS_IDS = (151643, 151645)  # B1.md §2, generation_config.json at the pinned revision
VOCAB_SIZE = 151936
NEW_TOKENS = 128
MAX_LEN = 302 + NEW_TOKENS  # the longest gate prompt plus the new tokens
READ_TIMEOUT_S, DEADLINE_S = 60, 300
# Batch runs (docs/prereg/B1-batch.md): a request may wait for admission for a long time with no
# bytes, which is not a stall, so each read may take as long as the whole request.
BATCH_TIMEOUT_S = 900
BATCH_MAX = 16          # B1-batch §1 / proposed ADR-019
BATCH_TOKEN_BUDGET = 2048
BATCH_POOLS = {"staggered": 320, "all": 64}   # B1-batch §3: G1 and G2 pools, in 16-token blocks
KV_BLOCK_SIZE = 16  # ADR-011
TIERS = {"strict": ("float32", "fp32", "math"), "bf16": ("bfloat16", "bf16", cal.BACKEND_B)}


class Codec:
    """docs/specs/server.md's production codec: raw text, no special tokens added, none
    skipped on decode (both tokenizers defaults are True, so both are passed)."""

    def __init__(self, model_dir):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)


def read_config(arguments):
    return json.loads(Path(arguments[0]).read_text())


# --- E ------------------------------------------------------------------------------------------


def serve_entry(arguments):
    """Party E: load, serve on the given port until the stop file appears, then stop the server
    and the engine thread before returning."""
    import torch
    import uvicorn
    from bellows.engine import Engine
    from bellows.model import qwen3
    from bellows.server import create_app

    config = read_config(arguments)
    model = qwen3.load(config["model_dir"], dtype=getattr(torch, config["dtype"]), device="cuda")
    pool = None
    if config.get("kv_blocks"):  # Phase 2: serve through the paged cache (2.2)
        from bellows.kv.allocator import KVPool

        pool = KVPool(model.config, config["kv_blocks"], block_size=KV_BLOCK_SIZE,
                      dtype=model.dtype, device="cuda")
    if config.get("batch"):  # Phase 3: the continuous-batching engine (B1-batch §1)
        from bellows.batch_engine import BatchEngine

        engine = BatchEngine(model, max_len=config["max_len"], eos_ids=set(config["eos_ids"]),
                             kv_pool=pool, max_batch=BATCH_MAX, token_budget=BATCH_TOKEN_BUDGET,
                             trace=True)
    else:
        engine = Engine(model, max_len=config["max_len"], eos_ids=set(config["eos_ids"]),
                        kv_pool=pool, prefix_cache=bool(config.get("prefix_cache")))
    engine.start()
    try:
        app = create_app(engine, Codec(config["model_dir"]))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=config["port"],
                                               log_level="warning"))
        # A thread that is not the main thread installs no signal handlers, so uvicorn cannot
        # re-raise a captured signal after shutdown.
        thread = threading.Thread(target=server.run, name="uvicorn")
        thread.start()
        stop = Path(config["stop_file"])
        while thread.is_alive() and not stop.exists():
            time.sleep(0.1)
        server.should_exit = True
        thread.join(30)
        if thread.is_alive():
            raise RuntimeError("uvicorn did not stop within 30 s")
    finally:
        engine.stop()
        if config.get("stats_file"):  # per-request prefix hits, in request order (B9.md §1)
            Path(config["stats_file"]).write_text(json.dumps(engine.stats))
        if config.get("trace_file") and getattr(engine, "trace", None) is not None:
            Path(config["trace_file"]).write_text(json.dumps(engine.trace))
    torch.cuda.synchronize()


async def _capture(base_url, body, timeout, deadline, release=None, vocab_size=VOCAB_SIZE):
    """`release`: an asyncio.Event a staggered sender (B1-batch §3, G1) waits on: set once the
    first token event is complete (`harness.FirstTokenWatch`), and when the request ends."""
    try:
        return await _capture_inner(base_url, body, timeout, deadline, release, vocab_size)
    finally:
        if release is not None:
            release.set()


async def _capture_inner(base_url, body, timeout, deadline, release, vocab_size=VOCAB_SIZE):
    import httpx

    harness = support_harness()
    limit = harness.MAX_BODY_BYTES
    watch = harness.FirstTokenWatch(vocab_size) if release is not None else None
    record = {"status": None, "content_type": None, "body": b"", "problem": None}
    try:
        async with asyncio.timeout(deadline):
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", f"{base_url}/generate", json=body) as r:
                    record["status"], record["content_type"] = r.status_code, r.headers.get(
                        "content-type")
                    async for chunk in r.aiter_raw():
                        record["body"] += chunk
                        if watch is not None and watch.feed(chunk):
                            release.set()
                        if len(record["body"]) > limit:
                            record["problem"] = "the response body passed the harness's limit"
                            break
    except TimeoutError:
        record["problem"] = f"the request ran past its {deadline} s deadline (connect to EOF)"
    except Exception as error:  # noqa: BLE001 - every failure is evidence, kept in the record
        record["problem"] = f"connection: {type(error).__name__}: {error}"
    return record


def capture_batch(base_url, requests, sending, *, timeout=BATCH_TIMEOUT_S,
                  deadline=BATCH_TIMEOUT_S, vocab_size=VOCAB_SIZE):
    """B1-batch §2–§3: every request ([(text, ignore_eos)]) to E concurrently, kept byte for byte.
    "all" (G2): `harness.burst`, every request written back to back in order with no wait on any
    response; "staggered" (G1): request k+1 once request k's first token event is complete. Each
    record also keeps client send and EOF times (perf_counter_ns)."""
    if sending not in ("staggered", "all"):
        raise ValueError(sending)
    bodies = [{"prompt": text, "max_new_tokens": NEW_TOKENS, "ignore_eos": ignore_eos}
              for text, ignore_eos in requests]

    async def one(body, release):
        t_send = time.perf_counter_ns()
        record = await _capture(base_url, body, timeout, deadline, release, vocab_size)
        record["t_send_ns"], record["t_eof_ns"] = t_send, time.perf_counter_ns()
        return record

    async def main():
        if sending == "all":
            return await support_harness().burst(base_url, bodies, timeout=timeout,
                                                 deadline=deadline)
        tasks = []
        for body in bodies:
            release = asyncio.Event()
            tasks.append(asyncio.create_task(one(body, release)))
            await release.wait()
        return [await t for t in tasks]

    records = asyncio.run(main())
    for record in records:
        record["body"] = base64.b64encode(record["body"]).decode("ascii")
    return records


def capture(base_url, text, ignore_eos, *, timeout=READ_TIMEOUT_S, deadline=DEADLINE_S):
    """One request to E, kept byte for byte. Returns a JSON-ready record (body in base64)."""
    body = {"prompt": text, "max_new_tokens": NEW_TOKENS, "ignore_eos": ignore_eos}
    record = asyncio.run(_capture(base_url, body, timeout, deadline))
    record["body"] = base64.b64encode(record["body"]).decode("ascii")
    return record


def support_harness():
    return support.load_harness()


def parse_capture(record, vocab_size, *, final=False):
    """E's token ids from a recorded response, or None if the harness would call it malformed.
    With `final`, (ids, final event), or (None, None)."""
    harness = support_harness()
    bad = (None, None) if final else None
    if record["problem"] or record["status"] != 200:
        return bad
    if (record["content_type"] or "").split(";")[0].strip().lower() != "text/event-stream":
        return bad
    lines, rest = harness.split_lines(base64.b64decode(record["body"]), final=True)
    try:
        if rest:
            return bad
        ids, event = harness.read_events([x.decode("utf-8") for x in lines], vocab_size,
                                         max_tokens=NEW_TOKENS)
    except (harness.Malformed, UnicodeDecodeError):
        return bad
    return (ids, event) if final else ids


# --- replay -------------------------------------------------------------------------------------


class Replay:
    """Serves recorded responses, keyed by (prompt text, ignore_eos), byte for byte.

    A capture that failed on the wire (deadline, connection error, oversized body) is answered
    with HTTP 502 and the reason as the body, so the harness records the prompt as malformed.
    """

    def __init__(self, captures):
        self.captures = captures

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"  # the body ends when the connection closes

            def do_POST(handler):
                request = json.loads(handler.rfile.read(int(handler.headers["Content-Length"])))
                record = self.captures[request["prompt"], request["ignore_eos"]]
                if record["problem"] or record["status"] is None:
                    handler.send_response(502)
                    handler.send_header("Content-Type", "text/plain")
                    handler.end_headers()
                    handler.wfile.write(f"capture failed: {record['problem']}".encode())
                    return
                handler.send_response(record["status"])
                if record["content_type"] is not None:
                    handler.send_header("Content-Type", record["content_type"])
                handler.end_headers()
                handler.wfile.write(base64.b64decode(record["body"]))

            def log_message(handler, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def stored_judge(scores):
    """A judge that returns scores computed earlier by a party: `scores` maps
    (prompt ids, continuation) to the Steps the real judge returned. An unknown query is a
    driver bug, so it raises instead of inventing a verdict."""
    harness = support_harness()
    table = {(tuple(s["prompt_ids"]), tuple(s["continuation"])): s["steps"] for s in scores}

    def score(prompt_ids, continuation):
        steps = table[tuple(prompt_ids), tuple(continuation)]
        return [harness.Step(s["token"], from_json_float(s["token_logit"]), tuple(s["top_ids"]),
                             tuple(from_json_float(x) for x in s["top_logits"]), s["finite"])
                for s in steps]

    return score


def to_json_float(x):
    """Strict JSON has no NaN or infinity, but a non-finite judge logit is evidence the parent's
    verdict must see (B1.md §5: FAIL for R, INVALID for O), so it travels as a string."""
    x = float(x)
    return x if math.isfinite(x) else repr(x)


def from_json_float(x):
    return float(x) if isinstance(x, str) else x


def steps_json(steps):
    return [{"token": s.token, "token_logit": to_json_float(s.token_logit),
             "top_ids": list(s.top_ids), "top_logits": [to_json_float(x) for x in s.top_logits],
             "finite": s.finite} for s in steps]


# --- R and O ------------------------------------------------------------------------------------


def judge_r_entry(arguments):
    """Party R: R's own greedy continuation (EOS ignored) and R's scores of E's streams."""
    import torch
    import harness
    from bellows import reference
    from bellows.model import qwen3

    config = read_config(arguments)
    model = qwen3.load(config["model_dir"], dtype=torch.float32, device="cuda")
    judge = harness.reference_judge(reference, model)
    out = {"greedy": [], "scores": []}
    for case in config["cases"]:
        ids = case["prompt_ids"]
        out["greedy"].append({"prompt_ids": ids,
                              "tokens": list(reference.greedy(model, ids, config["new_tokens"]))})
        if case["e_tokens"] is not None:
            out["scores"].append({"prompt_ids": ids, "continuation": case["e_tokens"],
                                  "steps": steps_json(judge(ids, case["e_tokens"]))})
    torch.cuda.synchronize()
    Path(config["out"]).write_text(support.encode_json(out))


def judge_o_entry(arguments):
    """Party O: transformers fp32, eager, no cache; scores of E's streams and R's continuations."""
    import torch
    import harness

    config = read_config(arguments)
    model = cal.load_model(config | {"device": "cuda"}, "float32", "eager")
    judge = harness.logits_judge(harness.oracle_last_logits(model))
    out = {"scores": []}
    for case in config["cases"]:
        ids = case["prompt_ids"]
        for continuation in (case["e_tokens"], case["r_tokens"]):
            if continuation is not None and harness.token_problems(continuation, VOCAB_SIZE) == []:
                out["scores"].append({"prompt_ids": ids, "continuation": continuation,
                                      "steps": steps_json(judge(ids, continuation))})
    torch.cuda.synchronize()
    Path(config["out"]).write_text(support.encode_json(out))


# --- driver -------------------------------------------------------------------------------------


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_healthy(base_url, process, timeout_s=300):
    import httpx

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"E exited ({process.returncode}) before /health answered")
        try:
            if httpx.get(f"{base_url}/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"E's /health did not answer 200 within {timeout_s} s")


def input_problems(model_dir):
    problems = [p for p in cal.input_problems(model_dir) if not p.startswith("calibration.jsonl")]
    if cal.sha256(GATE) != GATE_SHA256:
        problems.append(f"{GATE} does not match its registered sha256")
    return problems


def party(run_dir, name, entry, backend, dtype, config_path):
    evidence = run_dir / "parties" / name
    process = support.launch_party(ROOT, f"scripts.b1_gpu:{entry}", [str(config_path)],
                                   evidence=evidence, backend=backend, dtype=dtype,
                                   cuda_visible_devices="0")
    return process, evidence


def command_run(args):
    harness = support_harness()
    samples = Path(os.environ["BELLOWS_SAMPLES"])  # set by scripts/measurement.py
    run_dir = samples.parent
    problems = input_problems(args.model_dir)
    if problems:
        raise ValueError(problems)
    rules_sha = None
    if args.batch:
        from scripts import b1_batch_coverage as coverage

        rules_sha = coverage.rules_sha(ROOT)   # B1-batch §6: the rules in force at the start
    torch_dtype, e_dtype, e_backend = TIERS[args.tier]
    calibration = eps = None
    if args.tier == "bf16":
        eps = args.epsilon
        calibration = support.load_registered_calibration(ROOT, args.calibration,
                                                          args.calibration_commit, eps)
    codec = Codec(args.model_dir)
    prompts = [(r["id"], r["prompt"]) for r in map(json.loads, GATE.read_text().splitlines())]
    work = run_dir / "work"
    work.mkdir()

    # 1. E
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    e_config = work / "e.json"
    e_config.write_text(json.dumps({
        "model_dir": str(args.model_dir), "dtype": torch_dtype, "port": port, "max_len": MAX_LEN,
        "eos_ids": list(EOS_IDS), "stop_file": str(work / "stop"), "kv_blocks": args.kv_blocks,
        "prefix_cache": args.prefix_cache, "stats_file": str(work / "e-stats.json"),
        "batch": args.batch, "trace_file": str(work / "e-trace.json"),
    }))
    process, evidence = party(run_dir, "E", "serve_entry", e_backend, e_dtype, e_config)
    try:
        wait_healthy(base, process)
        order = [(text, mode) for _, text in prompts for mode in (True, False)]
        if args.batch:
            captures = dict(zip(order, capture_batch(base, order, args.batch)))
        else:
            captures = {(text, mode): capture(base, text, mode) for text, mode in order}
    finally:
        (work / "stop").touch()
        e_readbacks = support.finish_party(process, evidence, backend=e_backend, dtype=e_dtype,
                                           timeout=120)
    support.write_json(run_dir / "captures.json",
                       [{"prompt": t, "ignore_eos": m, **r} for (t, m), r in captures.items()])

    # 2. R, then 3. O
    cases = [{"prompt_ids": codec.encode(text),
              "e_tokens": parse_capture(captures[text, True], VOCAB_SIZE)} for _, text in prompts]
    r_config = work / "r.json"
    r_config.write_text(json.dumps({"model_dir": str(args.model_dir), "cases": cases,
                                    "new_tokens": NEW_TOKENS, "out": str(work / "r-out.json")}))
    process, evidence = party(run_dir, "R", "judge_r_entry", "math", "fp32", r_config)
    r_readbacks = support.finish_party(process, evidence, backend="math", dtype="fp32")
    r_out = support.read_json(work / "r-out.json")
    for case, greedy in zip(cases, r_out["greedy"]):
        case["r_tokens"] = greedy["tokens"]
    o_config = work / "o.json"
    o_config.write_text(json.dumps({"model_dir": str(args.model_dir), "cases": cases,
                                    "out": str(work / "o-out.json")}))
    process, evidence = party(run_dir, "O", "judge_o_entry", "math", "fp32", o_config)
    o_readbacks = support.finish_party(process, evidence, backend="math", dtype="fp32")
    o_out = support.read_json(work / "o-out.json")

    # 4. The verdict, from the harness, on E's recorded bytes.
    greedy = {tuple(g["prompt_ids"]): g["tokens"] for g in r_out["greedy"]}
    settings = {"E": e_readbacks["end"], "R": r_readbacks["end"], "O": o_readbacks["end"]}
    with Replay(captures) as replay_url:
        result = harness.run_b1(
            prompts, base_url=replay_url, encode=codec.encode, vocab_size=VOCAB_SIZE,
            eos_ids=set(EOS_IDS), max_new_tokens=NEW_TOKENS,
            r_score=stored_judge(r_out["scores"]), o_score=stored_judge(o_out["scores"]),
            r_greedy=lambda ids: greedy[tuple(ids)], eps=eps, settings=settings,
            calibration=calibration, timeout=BATCH_TIMEOUT_S if args.batch else READ_TIMEOUT_S,
            deadline=BATCH_TIMEOUT_S if args.batch else DEADLINE_S,
        )
    result["tier"] = args.tier
    result["kv_cache"] = ({"kind": "paged", "blocks": args.kv_blocks, "block_size": KV_BLOCK_SIZE,
                           "prefix_cache": args.prefix_cache}
                          if args.kv_blocks else {"kind": "contiguous"})
    if args.prefix_cache:
        result["prefix_hits"] = prefix_hits(work / "e-stats.json", prompts, codec)
    if args.batch:
        result["batch"] = {"sending": args.batch, "max_batch": BATCH_MAX,
                           "token_budget": BATCH_TOKEN_BUDGET, "timeout_s": BATCH_TIMEOUT_S,
                           "rules_sha": rules_sha,
                           "rules_sha_at_end": coverage.rules_sha(ROOT)}
        trace = json.loads((work / "e-trace.json").read_text())
        sent = []
        for key in order:
            ids, event = parse_capture(captures[key], VOCAB_SIZE, final=True)
            sent.append({"prompt_ids": codec.encode(key[0]), "tokens": ids,
                         "t_submit": None if event is None else event["timing"]["t_submit"]})
        result["coverage"] = coverage.check(trace, sent,
                                            run="G1" if args.batch == "staggered" else "G2")
        result["batch_verdict"] = coverage.verdict(result["summary"], result["coverage"])
        # Provisional: B1-batch §5 also needs the measurement wrapper's validity record, written
        # after this process exits, and the mutation score. scripts/b1_batch_verdict.py combines
        # them into the run's verdict.
        result["batch_verdict"]["provisional"] = True
        harness.apply_batch_verdict(result["summary"], result["coverage"])
    result["e_backend"] = e_backend
    result["start_settings"] = {"E": e_readbacks["start"], "R": r_readbacks["start"],
                                "O": o_readbacks["start"]}
    support.write_json(run_dir / "b1.json", result)
    with samples.open("a", encoding="utf-8") as out:
        for record in result["prompts"]:
            steps = sum(len((record.get(c) or {}).get("divergences", []))
                        for c in harness.COMPARISONS)
            out.write(json.dumps({"warmup": False, "metrics": {"divergent_steps": steps}}) + "\n")
    print(json.dumps({"verdict": result["summary"].get("verdict"),
                      "batch_verdict": result.get("batch_verdict"),
                      "failures": result["summary"].get("failures", [])[:10],
                      "invalid": result["summary"].get("invalid", [])}, indent=1))


def prefix_hits(stats_file, prompts, codec):
    """B9.md §1: each prompt is sent twice in a row (ignore_eos true, then false); the second
    must reuse every full block of the prompt but the last token's."""
    stats = json.loads(Path(stats_file).read_text())
    hits, evicted = stats["prefix_hits_per_request"], stats["prefix_evictions_per_request"]
    if len(hits) != 2 * len(prompts) or len(evicted) != len(hits):
        raise RuntimeError(f"{len(hits)} requests recorded, expected {2 * len(prompts)}")
    rows = []
    for i, (name, text) in enumerate(prompts):
        want = (len(codec.encode(text)) - 1) // KV_BLOCK_SIZE
        # Evictions are recorded, not judged: 2.3 shows up as cold prompts that still pass.
        rows.append({"prompt": name, "cold": hits[2 * i], "warm": hits[2 * i + 1],
                     "warm_required": want, "cold_evictions": evicted[2 * i],
                     "warm_evictions": evicted[2 * i + 1]})
    short = [r for r in rows if r["warm"] < r["warm_required"]]
    if short:
        raise RuntimeError(f"warm requests reused too few blocks: {short[:3]}")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--tier", choices=sorted(TIERS), required=True)
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--kv-blocks", type=int, default=None,
                     help="serve E through a paged KV pool of this many 16-token blocks (Phase 2)")
    run.add_argument("--prefix-cache", action="store_true",
                     help="with --kv-blocks: turn the prefix cache on (B9.md §1 precondition)")
    run.add_argument("--batch", choices=("staggered", "all"), default=None,
                     help="with --kv-blocks: serve through the batch engine and send concurrently "
                          "(B1-batch §3: staggered = G1, all = G2)")
    run.add_argument("--epsilon", type=float, help="bf16 tier: the ε copied into B1.md")
    run.add_argument("--calibration", type=Path, help="bf16 tier: the committed calibration.json")
    run.add_argument("--calibration-commit", help="bf16 tier: the full sha that committed it")
    args = parser.parse_args(argv)
    if args.batch and (args.kv_blocks != BATCH_POOLS[args.batch] or args.prefix_cache):
        parser.error(f"--batch {args.batch} needs --kv-blocks {BATCH_POOLS[args.batch]} and no "
                     "--prefix-cache (B1-batch §3, D4)")
    if args.tier == "bf16" and None in (args.epsilon, args.calibration, args.calibration_commit):
        parser.error("the bf16 tier needs --epsilon, --calibration and --calibration-commit")
    return command_run(args)


if __name__ == "__main__":
    sys.exit(main())
