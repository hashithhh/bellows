"""B1 ε calibration and the B1-strict premise check (docs/prereg/B1.md §6), on transformers only.

Bellows code is never loaded: a buggy engine must not put its own error into ε (§6 item 5).

Backend B (D7 item 5) is named here, in this file's commit, before any attempt: BACKEND_B.

Three commands:
- `probe`: the D7 item 5 feasibility probe. For each candidate backend, in its own bf16 party,
  the bf16 prefill and one cached decode step of every calibration batch. It records only whether
  SDPA raised. No judge, no logits compared, no ε. Run under the GPU lock; its output is
  committed with this script.
- `run`: one attempt, launched by scripts/measurement.py (lock, power, idle and environment
  checks; §6 item 8(a)). It starts two parties through scripts/b1_run_support.py: `bf16` (the
  candidates on backend B) and `fp32` (the premise candidates on `math`, then the judge O). Each
  party makes both runs (N = 2, §6 item 6): two complete passes over every batch size, in the same
  two processes.
- `finalize`: after the runner has written its summary, writes `calibration.json` with
  `write_calibration_result`, which keeps an invalid attempt and gives it no ε.

Candidate logit rows go to a scratch directory outside the repository (about 3.7 GB per attempt);
the committed record keeps the δ values, their summary, and every check.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from scripts import b1_run_support as support

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "docs/prereg/b1/calibration.jsonl"
SHA256 = {  # docs/prereg/B1.md §2 and §7 (D1, D6)
    "calibration.jsonl": "7cc8d044f1fddc51d53a3e836dc659c6fd7678bd48a840d2703451108305fb3f",
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
}
MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
BACKEND_B = "mem_efficient"  # D7's recommendation; the probe must show it runs every batch
PROBE_BACKENDS = ("mem_efficient", "flash", "cudnn", "math")
NEW_TOKENS = 128
RUNS = 2
PAD_ID = 151643  # <|endoftext|>; padded positions are masked and never scored
JUDGE_TOP = 5  # δ uses the judge's top 1 against each of its next four (§6 item 3)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def input_problems(model_dir, prompts=PROMPTS):
    """§6 item 8(e): prompt file, weights and tokenizer match the registered sha256s."""
    files = {"calibration.jsonl": Path(prompts), "model.safetensors": Path(model_dir) / "model.safetensors",
             "tokenizer.json": Path(model_dir) / "tokenizer.json"}
    problems = []
    for name, path in files.items():
        if not path.is_file():
            problems.append(f"{name} missing at {path}")
        elif sha256(path) != SHA256[name]:
            problems.append(f"{name} at {path} does not match its registered sha256")
    return problems


def prompt_ids(model_dir, prompts=PROMPTS):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    rows = [json.loads(line) for line in Path(prompts).read_text(encoding="utf-8").splitlines()]
    return [tokenizer.encode(r["prompt"], add_special_tokens=False).ids for r in rows]


def batches(count, size):
    """Consecutive prompts in file order (§6 item 2)."""
    return [list(range(start, min(start + size, count))) for start in range(0, count, size)]


# --- inside a party (torch imported only here, after run_party's D7 setup) --------------------


def load_model(config, dtype, attention):
    import torch
    import tqdm
    from transformers import AutoModelForCausalLM
    from transformers.utils import logging as hf_logging

    # The loading progress bar starts tqdm's monitor thread, and run_party refuses to read back
    # the policy while any thread other than the main one is alive.
    tqdm.tqdm.monitor_interval = 0
    hf_logging.disable_progress_bar()

    model = AutoModelForCausalLM.from_pretrained(
        config["model_dir"], dtype=getattr(torch, dtype), attn_implementation=attention,
    )
    return model.to(config["device"]).eval()


def generate(model, ids_list, new_tokens, *, keep_rows, pad_id=PAD_ID):
    """Greedy decode one left-padded batch with a KV cache, argmax on raw logits (lowest id on
    ties: torch.argmax returns the first maximum). EOS does not stop it (§6 item 2).

    Returns tokens [B, n], each step's full last-position logit row [B, n, V] in the model's
    dtype (or None), and whether each row was finite [B, n].
    """
    import torch

    device = next(model.parameters()).device
    width = max(len(x) for x in ids_list)
    ids = torch.full((len(ids_list), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(ids_list), width), dtype=torch.long)
    for row, x in enumerate(ids_list):
        ids[row, width - len(x):] = torch.tensor(x)
        mask[row, width - len(x):] = 1
    ids, mask = ids.to(device), mask.to(device)
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    tokens, rows, finite = [], [], []
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=True,
                    logits_to_keep=1)
        for step in range(new_tokens):
            last = out.logits[:, -1, :]
            finite.append(torch.isfinite(last).all(dim=-1).cpu())
            if keep_rows:
                rows.append(last.cpu())
            chosen = last.argmax(dim=-1)
            tokens.append(chosen.cpu())
            if step + 1 == new_tokens:
                break
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
            positions = positions[:, -1:] + 1
            out = model(input_ids=chosen[:, None], attention_mask=mask, position_ids=positions,
                        cache=out.cache, use_cache=True, logits_to_keep=1)
    return (torch.stack(tokens, 1), torch.stack(rows, 1) if keep_rows else None,
            torch.stack(finite, 1))


def all_candidates(model, config, *, keep_rows):
    """Both runs over every batch size, one at a time, in prompt order:
    yields ((run, batch), (tokens, rows, finite)). A generator, so the bf16 party holds one
    batch size's logit rows in memory (about 0.6 GB at 128 steps), not all six."""
    import torch

    ids = config["prompt_ids"]
    for run in range(1, config["runs"] + 1):
        for size in config["batch_sizes"]:
            parts = [generate(model, [ids[i] for i in chunk], config["new_tokens"],
                              keep_rows=keep_rows, pad_id=config["pad_id"])
                     for chunk in batches(len(ids), size)]
            yield (run, size), (
                torch.cat([p[0] for p in parts]),
                torch.cat([p[1] for p in parts]) if keep_rows else None,
                torch.cat([p[2] for p in parts]),
            )


def read_config(arguments):
    return json.loads(Path(arguments[0]).read_text())


def bf16_candidates(arguments):
    """Party `bf16`: candidates on backend B, saved with their full logit rows."""
    import torch

    config = read_config(arguments)
    model = load_model(config, "bfloat16", "sdpa")
    scratch = Path(config["scratch"])
    for (run, size), (tokens, rows, finite) in all_candidates(model, config, keep_rows=True):
        torch.save({"tokens": tokens, "rows": rows, "finite": finite},
                   scratch / f"bf16-run{run}-b{size}.pt")
    if config["device"] != "cpu":
        torch.cuda.synchronize()


def delta_values(steps, rows):
    """§6 item 3 at one candidate step: |(J[a] − J[b]) − (C[a] − C[b])| for the judge's top 1 `a`
    and each of its next four `b`, in float64 from the judge's fp32 and the candidate's bf16."""
    out = []
    for step, row in zip(steps, rows):
        a, others = step.top_ids[0], step.top_ids[1:JUDGE_TOP]
        ja = step.top_logits[0]
        ca = float(row[a])
        for b, jb in zip(others, step.top_logits[1:JUDGE_TOP]):
            out.append(abs((ja - jb) - (ca - float(row[b]))))
    return out


def judge_candidates(judge, prompts, tokens, finite, rows, *, label):
    """Judge every step of every candidate on its own prefix (§4): divergences with their
    margins, the smallest judge top-1/top-2 margin, δ when candidate rows are given (§6 item 3),
    and every non-finite row (§6 item 8(d))."""
    divergences, deltas, nonfinite, min_margin = [], [], [], math.inf
    for p, prompt in enumerate(prompts):
        steps = judge(prompt, tokens[p].tolist())
        for i, s in enumerate(steps):
            if not s.finite:
                nonfinite.append(f"judge on {label} prompt {p} step {i}")
            if not bool(finite[p, i]):
                nonfinite.append(f"candidate {label} prompt {p} step {i}")
            min_margin = min(min_margin, s.top_logits[0] - s.top_logits[1])
            if s.token != s.top_ids[0]:
                divergences.append({"prompt": p, "step": i, "token": s.token,
                                    "judge_top1": s.top_ids[0],
                                    "margin": s.top_logits[0] - s.token_logit})
        if rows is not None:
            deltas.extend(delta_values(steps, rows[p]))
    return {"divergences": divergences, "min_judge_margin": min_margin, "deltas": deltas,
            "nonfinite": nonfinite}


def fp32_premise_and_judge(arguments):
    """Party `fp32`: premise candidates (fp32, SDPA `math`, KV cache), then the judge O (fp32,
    eager, no cache) on every bf16 and premise candidate prefix (§4, §6 items 2–3)."""
    import torch
    import harness

    config = read_config(arguments)
    scratch = Path(config["scratch"])
    candidate = load_model(config, "float32", "sdpa")
    premise = dict(all_candidates(candidate, config, keep_rows=False))
    del candidate
    if config["device"] != "cpu":
        torch.cuda.empty_cache()
    judge = harness.logits_judge(harness.oracle_last_logits(load_model(config, "float32", "eager")),
                                 top_k=JUDGE_TOP)
    ids = config["prompt_ids"]
    report = {"delta": {}, "bf16_steps": {}, "premise": {}, "nonfinite": [], "incomplete": []}
    for run in range(1, config["runs"] + 1):
        for size in config["batch_sizes"]:
            key = f"run{run}-b{size}"
            saved = torch.load(scratch / f"bf16-run{run}-b{size}.pt")
            premise_tokens, _, premise_finite = premise[run, size]
            for kind, tokens, finite in (("bf16", saved["tokens"], saved["finite"]),
                                         ("premise", premise_tokens, premise_finite)):
                if tuple(tokens.shape) != (len(ids), config["new_tokens"]):
                    report["incomplete"].append(f"{kind} {key}: tokens {tuple(tokens.shape)}")
                    continue
                found = judge_candidates(judge, ids, tokens, finite,
                                         saved["rows"] if kind == "bf16" else None,
                                         label=f"{kind} {key}")
                report["nonfinite"] += found.pop("nonfinite")
                deltas = found.pop("deltas")
                if kind == "bf16":
                    report["delta"][key] = deltas
                    report["bf16_steps"][key] = found
                else:
                    report["premise"][key] = found
    def same_bf16(size, run):
        first, other = (torch.load(scratch / f"bf16-run{r}-b{size}.pt") for r in (1, run))
        return all(torch.equal(first[k], other[k]) for k in ("tokens", "rows"))

    later = range(2, config["runs"] + 1)
    report["bit_identical"] = {  # §6 item 6: reported, not required
        "bf16": all(same_bf16(s, r) for r in later for s in config["batch_sizes"]),
        "premise": all(torch.equal(premise[1, s][0], premise[r, s][0])
                       for r in later for s in config["batch_sizes"]),
    }
    (scratch / "judged.json").write_text(support.encode_json(report))


def attention_kernels(run):
    """Names of the GPU kernels `run()` launched that look like attention, from the profiler.
    Evidence of which SDPA implementation executed; no values are read."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        run()
    names = {e.name for e in prof.events() if e.device_type.name == "CUDA"}
    words = ("attention", "fmha", "flash", "sdpa", "softmax", "cudnn", "efficient")
    return sorted(n[:160] for n in names if any(w in n.lower() for w in words))


def probe_entry(arguments):
    """Feasibility probe body: prefill and one cached decode per calibration batch. It keeps no
    logits; it notes whether SDPA raised (D7 item 5) and, for each batch size, the attention
    kernels that ran (which implementation the one enabled backend dispatched to)."""
    config = read_config(arguments)
    model = load_model(config, "bfloat16", "sdpa")
    ids = config["prompt_ids"]
    outcome, kernels = {}, {}
    for size in config["batch_sizes"]:
        for chunk in batches(len(ids), size):
            label = f"b{size}:{chunk[0]}-{chunk[-1]}"
            prompts = [ids[i] for i in chunk]

            def run():
                generate(model, prompts, 2, keep_rows=False, pad_id=config["pad_id"])

            try:
                if f"b{size}" in kernels:
                    run()
                else:
                    kernels[f"b{size}"] = attention_kernels(run)
                outcome[label] = "ran"
            except RuntimeError as error:  # SDPA raises "No available kernel" (or similar)
                outcome[label] = f"raised: {str(error).splitlines()[0][:300]}"
    Path(config["probe_out"]).write_text(support.encode_json(
        {"batches": dict(sorted(outcome.items())), "attention_kernels": kernels}))


# --- driver (no torch here) -------------------------------------------------------------------


def write_config(scratch, model_dir, **extra):
    config = {"model_dir": str(model_dir), "scratch": str(scratch), "device": "cuda",
              "prompt_ids": prompt_ids(model_dir), "new_tokens": NEW_TOKENS, "runs": RUNS,
              "pad_id": PAD_ID,
              "batch_sizes": list(support.BATCH_SIZES), **extra}
    path = Path(scratch) / f"config-{len(list(Path(scratch).glob('config-*.json')))}.json"
    path.write_text(json.dumps(config))
    return path


def parties_dir(run_dir):
    return Path(run_dir) / "parties"


def party(run_dir, name, entry, backend, dtype, config):
    evidence = parties_dir(run_dir) / name
    process = support.launch_party(ROOT, f"scripts.b1_calibrate:{entry}", [str(config)],
                                   evidence=evidence, backend=backend, dtype=dtype,
                                   cuda_visible_devices="0")
    return support.finish_party(process, evidence, backend=backend, dtype=dtype)


def command_run(args):
    samples = Path(os.environ["BELLOWS_SAMPLES"])  # set by scripts/measurement.py
    run_dir = samples.parent
    problems = input_problems(args.model_dir)
    if problems:
        raise ValueError(f"§6 item 8(e): {problems}")
    scratch = Path(args.scratch) / run_dir.name
    scratch.mkdir(parents=True)
    config = write_config(scratch, args.model_dir)
    party(run_dir, "bf16", "bf16_candidates", BACKEND_B, "bf16", config)
    party(run_dir, "fp32", "fp32_premise_and_judge", "math", "fp32", config)
    judged = support.read_json(scratch / "judged.json")
    details = summarize_judged(judged)
    support.write_json(run_dir / "deltas.json", judged["delta"])
    support.write_json(run_dir / "details.json", details)
    with samples.open("a", encoding="utf-8") as out:
        for run in range(1, RUNS + 1):
            keys = [f"run{run}-b{s}" for s in support.BATCH_SIZES]
            values = [x for k in keys for x in judged["delta"].get(k, [])]
            # A missing batch is already in "incomplete"; finalize makes the attempt invalid.
            divergences = sum(len(judged["premise"][k]["divergences"]) for k in keys
                              if k in judged["premise"])
            out.write(json.dumps({"warmup": False, "metrics": {
                "delta_max": max(values) if values else math.nan,
                "fp32_divergences": divergences,
            }}) + "\n")


def summarize_judged(judged):
    """What the result keeps besides the δ values: the premise check, validity findings, and the
    bf16 candidates' own disagreements with O (informational; ε does not use them)."""
    premise = [dict(d, run_batch=k) for k, v in judged["premise"].items() for d in v["divergences"]]
    margins = [v["min_judge_margin"] for v in judged["premise"].values()]
    return {
        "backend_b": BACKEND_B,
        "model": MODEL, "revision": REVISION, "sha256": SHA256,
        "new_tokens": NEW_TOKENS, "runs": RUNS, "batch_sizes": list(support.BATCH_SIZES),
        "premise_divergences": premise,
        "premise_min_judge_margin": min(margins) if margins else None,
        "bf16_divergences_from_o": {k: v["divergences"] for k, v in judged["bf16_steps"].items()},
        "nonfinite": judged["nonfinite"],
        "incomplete": judged["incomplete"],
        "bit_identical_runs": judged["bit_identical"],
    }


def command_finalize(args):
    run_dir = Path(args.run_dir)
    runner = support.read_json(run_dir / "summary.json")
    invalid = []
    try:
        details = support.read_json(run_dir / "details.json")
        deltas = support.read_json(run_dir / "deltas.json")
    except (OSError, ValueError) as error:
        details, deltas = {}, {}
        invalid.append(f"calibration details missing: {error}")
    invalid += [f"§6 item 8(d) non-finite logits: {x}" for x in details.get("nonfinite", [])]
    invalid += [f"§6 item 8(c) incomplete: {x}" for x in details.get("incomplete", [])]
    by_batch = {s: [x for r in range(1, RUNS + 1) for x in deltas.get(f"run{r}-b{s}", [])]
                for s in support.BATCH_SIZES}
    divergences = details.get("premise_divergences")
    record = support.write_calibration_result(
        run_dir / "calibration.json",
        runner_summary=runner | {"calibration_details": details},
        delta_by_batch=by_batch,
        evidence={name: parties_dir(run_dir) / name for name in ("bf16", "fp32")},
        strict_divergences=len(divergences) if type(divergences) is list else None,
        invalid=invalid,
    )
    print(json.dumps({k: record[k] for k in ("valid", "invalid", "epsilon", "delta")}, indent=1))
    return 0 if record["valid"] else 1


def command_probe(args):
    problems = input_problems(args.model_dir)
    if problems:
        raise ValueError(problems)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True)
    scratch = Path(args.scratch) / out_dir.name
    scratch.mkdir(parents=True)
    result = {"backend_b": BACKEND_B, "purpose": "D7 item 5 feasibility probe; not an attempt",
              "backends": {}}
    for backend in PROBE_BACKENDS:
        outcome = scratch / f"probe-{backend}.json"
        config = write_config(scratch, args.model_dir, probe_out=str(outcome))
        try:
            party(out_dir, backend, "probe_entry", backend, "bf16", config)
            result["backends"][backend] = support.read_json(outcome)
        except ValueError as error:
            result["backends"][backend] = {"party": f"rejected: {error}"}
    support.write_json(out_dir / "probe.json", result)
    runs_everything = all(v == "ran" for v in result["backends"][BACKEND_B].get("batches", {"": 0}).values())
    print(json.dumps(result, indent=1))
    return 0 if runs_everything else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "probe"):
        p = sub.add_parser(name)
        p.add_argument("--model-dir", type=Path, required=True)
        p.add_argument("--scratch", type=Path,
                       default=Path.home() / ".cache/bellows-calibration")
        if name == "probe":
            p.add_argument("--out", type=Path, required=True)
    sub.add_parser("finalize").add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    return {"run": command_run, "probe": command_probe, "finalize": command_finalize}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
