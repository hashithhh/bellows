"""B10: Crucible served end to end (bench/prereg/B10.md). Two commands, each run under
scripts/measurement.py:

    python -m bench.b10 gate --model-dir <converted dir> --checkpoint <final.pt> --run G1|G2
    python -m bench.b10 perf --model-dir <converted dir> --warmup 1 --n 5

`gate` is B1-batch's strict tier with the Crucible parties (§4): E is Bellows' batch engine and
server on the Crucible forward; R is bellows.reference on the same forward; O is Crucible's own
training code (tests/oracle/crucible_model.py) loading the original checkpoint, so O shares
neither the conversion nor the forward with E. The parties run one after another, each a fresh
fp32 `math` party, and the verdict comes from the same harness as every Qwen B1 run, on E's
recorded bytes. Finalize with `python -m scripts.b1_batch_verdict <run> --registration b10
--mutants-log <log>`.

`perf` is bench/sweep.py's B2 workload on Crucible (§5), only after both gate runs PASS.
"""

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

from scripts import b1_gpu
from scripts import b1_run_support as support

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "docs/prereg/b10/gate.jsonl"
GATE_SHA256 = "2ea4dbe5825391680b2005740c47544406823487204e40f9705f262c904f23f6"
CHECKPOINT_SHA256 = "4a80d07c8b7aa44c210dad2e3855bf424148e7dba33f460617d2a7afa18e3ab4"
TOKENIZER_SHA256 = "af52c71119d485d9d17983434e47736a6322195ee3cccb4c2424f232c6824923"
VOCAB_SIZE, EOS_IDS = 2049, (2048,)
NEW_TOKENS = 128
MAX_LEN = 512                          # Crucible's context
RUNS = {"G1": ("staggered", 320), "G2": ("all", 96)}   # B10 §4 as amended 2026-12-15
BLOCK_SIZE, MAX_BATCH, TOKEN_BUDGET = 16, 16, 2048
PERF_PROMPT, PERF_IDS = " the" * 128, (262,) * 128      # §5, checked before any cohort
RULES = ("docs/prereg/B1.md", "docs/prereg/B1-batch.md", "bench/prereg/B10.md")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def input_problems(model_dir, checkpoint):
    """Every registered input matches its sha256, and the converted weights are the ones
    convert_crucible.py wrote from this checkpoint."""
    model_dir = Path(model_dir)
    problems = []
    if sha256(GATE) != GATE_SHA256:
        problems.append(f"{GATE} does not match its registered sha256")
    if sha256(checkpoint) != CHECKPOINT_SHA256:
        problems.append(f"{checkpoint} is not the registered Crucible checkpoint")
    source = json.loads((model_dir / "SOURCE.json").read_text())
    if source.get("checkpoint_sha256") != CHECKPOINT_SHA256:
        problems.append("the model directory was not converted from the registered checkpoint")
    for name in ("model.safetensors", "tokenizer.model"):
        if sha256(model_dir / name) != source.get(name):
            problems.append(f"{name} differs from the one convert_crucible.py wrote")
    if source.get("tokenizer.model") != TOKENIZER_SHA256:
        problems.append("tokenizer.model is not the registered Crucible tokenizer")
    return problems


def _git_rules():
    import subprocess

    out = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%H", "--", *RULES],
                         check=True, capture_output=True, text=True)
    return out.stdout.strip()


# --- parties ------------------------------------------------------------------------------------


def serve_entry(arguments):
    """Party E: Crucible behind the batch engine and the real server, until the stop file."""
    import torch
    import uvicorn

    from bellows.batch_engine import BatchEngine
    from bellows.kv.allocator import KVPool
    from bellows.model import crucible
    from bellows.server import create_app

    config = b1_gpu.read_config(arguments)
    model = crucible.load(config["model_dir"], dtype=torch.float32, device="cuda")
    pool = KVPool(model.config, config["kv_blocks"], block_size=BLOCK_SIZE, dtype=model.dtype,
                  device="cuda")
    engine = BatchEngine(model, max_len=MAX_LEN, eos_ids=set(EOS_IDS), kv_pool=pool,
                         max_batch=MAX_BATCH, token_budget=TOKEN_BUDGET, trace=True)
    engine.start()
    try:
        app = create_app(engine, crucible.Codec(config["model_dir"]))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=config["port"],
                                               log_level="warning"))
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
        Path(config["trace_file"]).write_text(json.dumps(engine.trace))
    torch.cuda.synchronize()


def judge_r_entry(arguments):
    """Party R: bellows.reference on the Crucible forward, fp32, no cache."""
    import torch

    import harness
    from bellows import reference
    from bellows.model import crucible

    config = b1_gpu.read_config(arguments)
    model = crucible.load(config["model_dir"], dtype=torch.float32, device="cuda")
    judge = harness.reference_judge(reference, model)
    out = {"greedy": [], "scores": []}
    for case in config["cases"]:
        ids = case["prompt_ids"]
        out["greedy"].append({"prompt_ids": ids,
                              "tokens": list(reference.greedy(model, ids, NEW_TOKENS))})
        if case["e_tokens"] is not None:
            out["scores"].append({"prompt_ids": ids, "continuation": case["e_tokens"],
                                  "steps": b1_gpu.steps_json(judge(ids, case["e_tokens"]))})
    torch.cuda.synchronize()
    Path(config["out"]).write_text(support.encode_json(out))


def load_oracle(checkpoint, device):
    """Crucible's own Transformer with the original checkpoint's weights (not the converted
    file), so O depends on neither the converter nor Bellows' forward."""
    import torch

    sys.path.insert(0, str(ROOT / "tests"))
    from oracle import crucible_model

    if sha256(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError(f"{checkpoint} is not the registered checkpoint")
    # weights_only=False: the checkpoint also holds a numpy RNG state; sha256-checked above.
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = crucible_model.Transformer(crucible_model.ModelConfig(**saved["model_config"]))
    model.load_state_dict(saved["model"])
    return model.to(device=device, dtype=torch.float32).eval()


def judge_o_entry(arguments):
    """Party O: Crucible's own training code, fp32, no cache; scores of E's and R's streams."""
    import torch

    import harness

    config = b1_gpu.read_config(arguments)
    judge = harness.logits_judge(harness.crucible_last_logits(
        load_oracle(config["checkpoint"], "cuda")))
    out = {"scores": []}
    for case in config["cases"]:
        ids = case["prompt_ids"]
        for continuation in (case["e_tokens"], case["r_tokens"]):
            if continuation is not None and harness.token_problems(continuation, VOCAB_SIZE) == []:
                out["scores"].append({"prompt_ids": ids, "continuation": continuation,
                                      "steps": b1_gpu.steps_json(judge(ids, continuation))})
    torch.cuda.synchronize()
    Path(config["out"]).write_text(support.encode_json(out))


def party(run_dir, name, entry, config_path):
    evidence = run_dir / "parties" / name
    process = support.launch_party(ROOT, f"bench.b10:{entry}", [str(config_path)],
                                   evidence=evidence, backend="math", dtype="fp32",
                                   cuda_visible_devices="0")
    return process, evidence


# --- gate ---------------------------------------------------------------------------------------


def command_gate(args):
    from bellows.model.crucible import Codec
    from scripts import b1_batch_coverage as coverage

    harness = support.load_harness()
    samples = Path(os.environ["BELLOWS_SAMPLES"])  # set by scripts/measurement.py
    run_dir = samples.parent
    problems = input_problems(args.model_dir, args.checkpoint)
    if problems:
        raise ValueError(problems)
    rules_at_start = _git_rules()
    sending, blocks = RUNS[args.run]
    codec = Codec(args.model_dir)
    prompts = [(r["id"], r["prompt"]) for r in map(json.loads, GATE.read_text().splitlines())]
    work = run_dir / "work"
    work.mkdir()

    # 1. E
    port = b1_gpu.free_port()
    base = f"http://127.0.0.1:{port}"
    e_config = work / "e.json"
    e_config.write_text(json.dumps({
        "model_dir": str(args.model_dir), "port": port, "kv_blocks": blocks,
        "stop_file": str(work / "stop"), "trace_file": str(work / "e-trace.json")}))
    process, evidence = party(run_dir, "E", "serve_entry", e_config)
    order = [(text, mode) for _, text in prompts for mode in (True, False)]
    try:
        b1_gpu.wait_healthy(base, process)
        captures = dict(zip(order, b1_gpu.capture_batch(base, order, sending,
                                                         vocab_size=VOCAB_SIZE)))
    finally:
        (work / "stop").touch()
        e_readbacks = support.finish_party(process, evidence, backend="math", dtype="fp32",
                                           timeout=120)
    support.write_json(run_dir / "captures.json",
                       [{"prompt": t, "ignore_eos": m, **r} for (t, m), r in captures.items()])

    # 2. R, then 3. O
    cases = [{"prompt_ids": codec.encode(text),
              "e_tokens": b1_gpu.parse_capture(captures[text, True], VOCAB_SIZE)}
             for _, text in prompts]
    r_config = work / "r.json"
    r_config.write_text(json.dumps({"model_dir": str(args.model_dir), "cases": cases,
                                    "out": str(work / "r-out.json")}))
    process, evidence = party(run_dir, "R", "judge_r_entry", r_config)
    r_readbacks = support.finish_party(process, evidence, backend="math", dtype="fp32")
    r_out = support.read_json(work / "r-out.json")
    for case, greedy in zip(cases, r_out["greedy"]):
        case["r_tokens"] = greedy["tokens"]
    o_config = work / "o.json"
    o_config.write_text(json.dumps({"checkpoint": str(args.checkpoint), "cases": cases,
                                    "out": str(work / "o-out.json")}))
    process, evidence = party(run_dir, "O", "judge_o_entry", o_config)
    o_readbacks = support.finish_party(process, evidence, backend="math", dtype="fp32")
    o_out = support.read_json(work / "o-out.json")

    # 4. The verdict, from the harness, on E's recorded bytes.
    greedy = {tuple(g["prompt_ids"]): g["tokens"] for g in r_out["greedy"]}
    settings = {"E": e_readbacks["end"], "R": r_readbacks["end"], "O": o_readbacks["end"]}
    with b1_gpu.Replay(captures) as replay_url:
        result = harness.run_b1(
            prompts, base_url=replay_url, encode=codec.encode, vocab_size=VOCAB_SIZE,
            eos_ids=set(EOS_IDS), max_new_tokens=NEW_TOKENS,
            r_score=b1_gpu.stored_judge(r_out["scores"]),
            o_score=b1_gpu.stored_judge(o_out["scores"]),
            r_greedy=lambda ids: greedy[tuple(ids)], eps=None, settings=settings,
            calibration=None, timeout=b1_gpu.BATCH_TIMEOUT_S, deadline=b1_gpu.BATCH_TIMEOUT_S)
    result["tier"] = "strict"
    result["model"] = "crucible-s25"
    result["kv_cache"] = {"kind": "paged", "blocks": blocks, "block_size": BLOCK_SIZE,
                          "prefix_cache": False}
    result["batch"] = {"sending": sending, "max_batch": MAX_BATCH, "token_budget": TOKEN_BUDGET,
                       "timeout_s": b1_gpu.BATCH_TIMEOUT_S, "rules_sha": rules_at_start,
                       "rules_sha_at_end": _git_rules()}
    trace = json.loads((work / "e-trace.json").read_text())
    sent = []
    for key in order:
        ids, event = b1_gpu.parse_capture(captures[key], VOCAB_SIZE, final=True)
        sent.append({"prompt_ids": codec.encode(key[0]), "tokens": ids,
                     "t_submit": None if event is None else event["timing"]["t_submit"]})
    result["coverage"] = coverage.check(trace, sent, run=args.run)
    result["batch_verdict"] = coverage.verdict(result["summary"], result["coverage"])
    result["batch_verdict"]["provisional"] = True   # finalized by scripts/b1_batch_verdict.py
    harness.apply_batch_verdict(result["summary"], result["coverage"])
    result["e_backend"] = "math"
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


# --- perf ---------------------------------------------------------------------------------------


def perf_entry(arguments):
    """bench.sweep's party, with Crucible, its codec and EOS, and a 512-token context."""
    import torch

    from bench import sweep
    from bellows.kv.allocator import KVPool
    from bellows.model import crucible

    config = json.loads(Path(arguments[0]).read_text())
    codec = crucible.Codec(config["model_dir"])
    if tuple(codec.encode(PERF_PROMPT)) != PERF_IDS:
        raise RuntimeError("B10 perf prompt does not tokenise as registered")
    model = crucible.load(config["model_dir"], dtype=torch.float32, device="cuda")

    def make_pool():
        return KVPool(model.config, sweep.BLOCKS, block_size=BLOCK_SIZE, dtype=model.dtype,
                      device="cuda")

    probe = make_pool()
    kv_pool = {"blocks": sweep.BLOCKS, "block_size": BLOCK_SIZE, "dtype": str(model.dtype),
               "bytes": probe.k.numel() * probe.k.element_size() * 2,
               "k_shape": list(probe.k.shape)}
    del probe
    baseline = sweep.release()
    workload = {"prompt": PERF_PROMPT, "prompt_ids": PERF_IDS}
    details = Path(config["details"])
    trials = []
    for trial in range(config["warmup"] + config["n"]):
        t0 = time.perf_counter_ns()
        warmups, results, after = {}, {}, {}
        try:
            for arm in sweep.arm_order(trial, config["arms"]):
                results[arm] = {}
                sweep.run_arm(arm, model, codec, set(EOS_IDS), tuple(config["levels"]),
                              make_pool, warmups=warmups, results=results[arm],
                              max_len=MAX_LEN, workload=workload)
                after[arm] = sweep.release()
                if after[arm] - baseline >= kv_pool["bytes"] // 2:
                    raise RuntimeError(f"{arm} arm left {after[arm] - baseline} bytes allocated")
        except BaseException as e:
            trials.append({"trial": trial, "error": repr(e), "warmup_cohorts": warmups,
                           "results": {a: {str(c): r for c, r in v.items()}
                                       for a, v in results.items()}})
            details.write_text(json.dumps({"kv_pool": kv_pool, "trials": trials}))
            raise
        trials.append({"trial": trial, "warmup": trial < config["warmup"],
                       "wall_s": (time.perf_counter_ns() - t0) / 1e9,
                       "warmup_cohorts": warmups, "cuda_allocated_after_arm": after,
                       "results": {a: {str(c): r for c, r in v.items()}
                                   for a, v in results.items()}})
        with open(config["samples"], "a", encoding="utf-8") as out:
            out.write(json.dumps(sweep.sample_row(trial, trial < config["warmup"], results))
                      + "\n")
        details.write_text(json.dumps({"kv_pool": kv_pool, "trials": trials}))


def command_perf(args):
    samples = Path(os.environ["BELLOWS_SAMPLES"])
    run_dir = samples.parent
    work = run_dir / "work"
    work.mkdir()
    config = work / "perf.json"
    config.write_text(json.dumps({
        "model_dir": str(args.model_dir), "samples": str(samples),
        "details": str(run_dir / "details.json"), "levels": [16],
        "arms": ["sequential", "static", "continuous"], "warmup": args.warmup, "n": args.n}))
    evidence = run_dir / "parties" / "perf"
    process = support.launch_party(ROOT, "bench.b10:perf_entry", [str(config)],
                                   evidence=evidence, backend="math", dtype="fp32",
                                   cuda_visible_devices="0")
    support.finish_party(process, evidence, backend="math", dtype="fp32")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gate = sub.add_parser("gate")
    gate.add_argument("--model-dir", type=Path, required=True)
    gate.add_argument("--checkpoint", type=Path, required=True)
    gate.add_argument("--run", choices=sorted(RUNS), required=True)
    perf = sub.add_parser("perf")
    perf.add_argument("--model-dir", type=Path, required=True)
    perf.add_argument("--warmup", type=int, default=1)
    perf.add_argument("--n", type=int, default=5)
    args = parser.parse_args(argv)
    (command_gate if args.command == "gate" else command_perf)(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
