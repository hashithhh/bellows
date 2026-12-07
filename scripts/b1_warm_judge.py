"""ADR-017: judge the cache-hit ("warm") streams of a B1 prefix-cache run by R and O. Also the
ignore_eos=false streams of a B1 batch run (proposed ADR-018, docs/prereg/B1-batch.md §6).

B9.md §1 sends each gate prompt twice with the prefix cache on: the ignore_eos=true stream runs
cold, the ignore_eos=false stream reuses its blocks. B1 judges only the cold stream by R and O,
and §8 then demands the warm stream equal it. In bf16 the warm stream prefills a shorter tail,
a different computation, so a near-tie can flip without a bug (results/b1-bf16-prefix-20261206).

This script takes such a run's recorded bytes (captures.json) and judges every warm stream the
way B1 judges a cold one: E-by-R and E-by-O with the run's ε, each stream stopping at its own
first EOS. It runs fresh R and O parties (fp32), so it needs the GPU lock, not the power cap: it
times nothing. It does not change the run's registered verdict; until Hashith accepts ADR-017
its output is evidence for that decision, not a B1 result.

    scripts/with_gpu_lock.sh .venv/bin/python -m scripts.b1_warm_judge RUN_DIR OUT_DIR \
        --model-dir DIR --epsilon E
"""

import argparse
import base64
import hashlib
from importlib import metadata
import subprocess
import json
from pathlib import Path

from scripts import b1_gpu as gpu
from scripts import b1_run_support as support


def warm_stream(record, vocab_size):
    """(tokens, reason) of a recorded ignore_eos=false response, or None if malformed."""
    harness = gpu.support_harness()
    tokens = gpu.parse_capture(record, vocab_size)
    if tokens is None:
        return None
    lines, _ = harness.split_lines(base64.b64decode(record["body"]), final=True)
    _, final = harness.read_events([x.decode("utf-8") for x in lines], vocab_size,
                                   max_tokens=gpu.NEW_TOKENS)
    return tokens, final.get("reason")


def judge(cases, r_score, o_score, eps, eos_ids):
    """Per prompt: the warm stream judged like a cold one. `cases` are dicts with name,
    prompt_ids, warm (tokens or None) and reason. A warm stream passes when it is well formed,
    has no divergence at or above ε against R and against O, and stops exactly at its own first
    EOS (or runs the full length with none)."""
    harness = gpu.support_harness()
    rows = []
    for case in cases:
        row = {"prompt": case["name"]}
        warm = case["warm"]
        if warm is None:
            row.update(ok=False, problem="malformed warm stream")
            rows.append(row)
            continue
        ids = case["prompt_ids"]
        first = next((i for i, t in enumerate(warm) if t in eos_ids), None)
        want_len = gpu.NEW_TOKENS if first is None else first + 1
        want_reason = "length" if first is None else "eos"
        row["eos_ok"] = len(warm) == want_len and case["reason"] == want_reason
        row["e_by_r"] = harness.compare(r_score(ids, warm), eps, warm)
        row["e_by_o"] = harness.compare(o_score(ids, warm), eps, warm)
        failing = [c for c in ("e_by_r", "e_by_o")
                   if row[c]["divergences"] or row[c]["incomplete"] or row[c]["nonfinite_steps"]]
        row["failing"] = failing
        row["ok"] = row["eos_ok"] and not failing
        for c in ("e_by_r", "e_by_o"):
            row[c].pop("per_step")  # bulky; the parties' raw scores stay in work/
        rows.append(row)
    return {"prompts": rows,
            "summary": {"verdict": "pass" if all(r["ok"] for r in rows) else "fail",
                        # B1.md §5: a non-finite O logit is a broken oracle, not a failure.
                        "o_nonfinite": [r["prompt"] for r in rows
                                        if "e_by_o" in r and r["e_by_o"]["nonfinite_steps"]],
                        "failing": [r["prompt"] for r in rows if not r["ok"]],
                        "allowed_near_ties": sum(len(r[c]["allowed_near_ties"])
                                                 for r in rows if "e_by_r" in r
                                                 for c in ("e_by_r", "e_by_o")),
                        "largest_allowed_margin": max(
                            (t["margin"] for r in rows if "e_by_r" in r
                             for c in ("e_by_r", "e_by_o") for t in r[c]["allowed_near_ties"]),
                            default=None),
                        "epsilon": eps}}


def code_state():
    """HEAD and whether tracked files differ from it (results/ holds untracked attempts)."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=gpu.ROOT, check=True, capture_output=True,
                              text=True).stdout.strip()

    return {"git_sha": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--epsilon", type=float, required=True)
    args = parser.parse_args(argv)
    # R and the gate come from this checkout: the finalizer requires it to be the measured code.
    # Taken before anything is written; tracked files only, since results/ holds untracked runs.
    code = code_state()
    # Inputs checked before they are used and again after both parties ran (start and end, as
    # measurement.py checks its environment), so a file swapped mid-run cannot pass.
    inputs_at_start = gpu.input_problems(args.model_dir)

    run = json.loads((args.run_dir / "b1.json").read_text())
    # Also batch runs with the cache off (docs/prereg/B1-batch.md §6): there the second stream
    # ran in a different batch rather than on cached blocks; the judging is the same.
    if not (run.get("kv_cache", {}).get("prefix_cache") or run.get("batch")):
        raise ValueError(f"{args.run_dir} is neither a prefix-cache run nor a batch run")
    # One read: the bytes hashed below are the bytes judged.
    raw = (args.run_dir / "captures.json").read_bytes()
    captures = {(c["prompt"], c["ignore_eos"]): c for c in json.loads(raw)}
    codec = gpu.Codec(args.model_dir)
    prompts = [(r["id"], r["prompt"]) for r in map(json.loads, gpu.GATE.read_text().splitlines())]
    cases = []
    for name, text in prompts:
        parsed = warm_stream(captures[text, False], gpu.VOCAB_SIZE)
        cases.append({"name": name, "prompt_ids": codec.encode(text),
                      "warm": None if parsed is None else parsed[0],
                      "reason": None if parsed is None else parsed[1]})

    out = args.out_dir
    work = out / "work"
    work.mkdir(parents=True)
    party_cases = [{"prompt_ids": c["prompt_ids"], "e_tokens": c["warm"], "r_tokens": None}
                   for c in cases]
    r_config = work / "r.json"
    r_config.write_text(json.dumps({"model_dir": str(args.model_dir), "cases": party_cases,
                                    "new_tokens": gpu.NEW_TOKENS, "out": str(work / "r-out.json")}))
    process, evidence = gpu.party(out, "R", "judge_r_entry", "math", "fp32", r_config)
    support.finish_party(process, evidence, backend="math", dtype="fp32")
    o_config = work / "o.json"
    o_config.write_text(json.dumps({"model_dir": str(args.model_dir), "cases": party_cases,
                                    "out": str(work / "o-out.json")}))
    process, evidence = gpu.party(out, "O", "judge_o_entry", "math", "fp32", o_config)
    support.finish_party(process, evidence, backend="math", dtype="fp32")

    r_score = gpu.stored_judge(support.read_json(work / "r-out.json")["scores"])
    o_score = gpu.stored_judge(support.read_json(work / "o-out.json")["scores"])
    result = judge(cases, r_score, o_score, args.epsilon, set(gpu.EOS_IDS))
    result["source_run"] = str(args.run_dir)
    # Binds the judgment to this attempt's recorded bytes, whatever path it is read from later.
    result.update(code)
    # Checked again at the end, as measurement.py does: R and O ran from this live checkout.
    result["code_changed"] = code_state() != code
    result["input_problems"] = ([f"start: {x}" for x in inputs_at_start]
                                + [f"end: {x}" for x in gpu.input_problems(args.model_dir)])
    result["captures_sha256"] = hashlib.sha256(raw).hexdigest()
    # B1.md §2 pins the software; the parties run on this interpreter.
    result["packages"] = {name: metadata.version(name)
                          for name in ("torch", "transformers", "tokenizers")}
    support.write_json(out / "warm.json", result)
    print(json.dumps(result["summary"], indent=1))
    return 0 if result["summary"]["verdict"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
