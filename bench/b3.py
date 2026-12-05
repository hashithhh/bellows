"""B3: resident sequences in an equal KV budget, paged vs padded (bench/prereg/B3.md).

Run under scripts/measurement.py with --warmup 1 --n 5. The parent launches one D7 party
(bf16, backend B, the B1 bf16 policy) that loads the model once and runs every scan; one sample
row per round holds the three arms' resident counts. B3 is accounting: the counts are fixed by
the workload (B3.md §4 predicts 18 / 9 / 18), so a count that differs between rounds stops the
attempt as a bug.
"""

import argparse
import json
import os
from pathlib import Path
import sys

BLOCK_SIZE = 16
BLOCKS = 1170                   # B3.md §2: ⌊2 GiB / (16 × 114,688 B)⌋
SLOTS = BLOCKS * BLOCK_SIZE     # 18,720
MAX_CONTEXT = 2048
LENGTHS = (512, 768, 1024, 1280)
NEW_TOKENS = 128
TOKEN = 23811                   # " hello"
ROUNDS = 6                      # 1 warm-up + 5 measured
ORDERS = (("padded", "paged", "exact"), ("paged", "exact", "padded"), ("exact", "padded", "paged"))
PREDICTED = {"paged": 18, "padded": 9, "exact": 18}
DEVICE = "cuda"


def sync(torch):
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def predict(arm):
    """B3.md §4's arithmetic, for checking the scan against."""
    used = n = 0
    while True:
        length = LENGTHS[n % len(LENGTHS)]
        need = (-(-(length + NEW_TOKENS - 1) // BLOCK_SIZE) if arm == "paged"
                else MAX_CONTEXT if arm == "padded" else length + NEW_TOKENS)
        if used + need > (BLOCKS if arm == "paged" else SLOTS):
            return n
        used, n = used + need, n + 1


def scan(arm, model, torch):
    """Admit requests one at a time until the first refusal; return the admission record."""
    from bellows.kv.allocator import KVPool, OutOfBlocks
    from bellows.kv.block_table import PagedKVCache

    pool = (KVPool(model.config, BLOCKS, block_size=BLOCK_SIZE, dtype=model.dtype, device=DEVICE)
            if arm == "paged" else None)
    live, reserved, admissions = [], 0, []
    refusal = None
    while refusal is None:
        length = LENGTHS[len(live) % len(LENGTHS)]
        if arm == "paged":
            cache = PagedKVCache(pool, MAX_CONTEXT)
        else:
            want = MAX_CONTEXT if arm == "padded" else length + NEW_TOKENS
            if reserved + want > SLOTS:
                refusal = {"request": len(live), "prompt_tokens": length, "reserve_slots": want,
                           "reserved_slots": reserved}
                break
            cache = model.new_cache(want)  # the Phase 1 contiguous cache: the reservation
            reserved += want
        try:
            ids = torch.full((length,), TOKEN, dtype=torch.long, device=DEVICE)
            for step in range(NEW_TOKENS):
                token = int(torch.argmax(model(ids, cache)[-1]))  # greedy, EOS ignored
                if step < NEW_TOKENS - 1:  # the 128th token is never fed back: no KV for it
                    ids = torch.tensor([token], dtype=torch.long, device=DEVICE)
        except OutOfBlocks as error:
            cache.release()
            refusal = {"request": len(live), "prompt_tokens": length, "error": str(error)}
            break
        sync(torch)
        live.append(cache)
        admissions.append({"request": len(live) - 1, "prompt_tokens": length,
                           "kv_tokens": len(cache),
                           "blocks": len(cache.block_ids) if arm == "paged" else None})
    check(arm, live, pool)
    record = {"arm": arm, "resident": len(live), "admissions": admissions, "refusal": refusal,
              "free_blocks": pool.allocator.num_free if pool else None,
              "reserved_slots": reserved if pool is None else None,
              "cuda_allocated": torch.cuda.memory_allocated() if DEVICE == "cuda" else None,
              "cuda_reserved": torch.cuda.memory_reserved() if DEVICE == "cuda" else None}
    del live, pool
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return record


def check(arm, live, pool):
    """B3.md §3: every live request holds exactly its tokens, and no block has two owners."""
    for i, cache in enumerate(live):
        want = LENGTHS[i % len(LENGTHS)] + NEW_TOKENS - 1
        if len(cache) != want:
            raise RuntimeError(f"{arm} request {i} holds {len(cache)} tokens, expected {want}")
    if arm == "paged":
        owned = [b for cache in live for b in cache.block_ids]
        if len(owned) != len(set(owned)):
            raise RuntimeError("a block is owned by two requests")
        for cache in live:
            if len(cache.block_ids) != -(-len(cache) // BLOCK_SIZE):
                raise RuntimeError("a request holds more blocks than its tokens need")
        if pool.allocator.num_free != BLOCKS - len(owned):
            raise RuntimeError("free list and block tables disagree")


def party_entry(arguments):
    import torch

    from bellows.model import qwen3

    config = json.loads(Path(arguments[0]).read_text())
    model = qwen3.load(config["model_dir"], dtype=torch.bfloat16, device=DEVICE)
    sync(torch)
    loaded = {"cuda_allocated": torch.cuda.memory_allocated(),
              "cuda_reserved": torch.cuda.memory_reserved()}
    rounds = []
    for r in range(ROUNDS):
        order = ORDERS[r % len(ORDERS)]
        results = {arm: scan(arm, model, torch) for arm in order}
        rounds.append({"round": r, "warmup": r == 0, "order": order, "scans": results})
        counts = {arm: results[arm]["resident"] for arm in PREDICTED}
        with open(config["samples"], "a", encoding="utf-8") as out:
            out.write(json.dumps({"warmup": r == 0, "metrics": {
                "paged_resident": counts["paged"], "padded_resident": counts["padded"],
                "exact_resident": counts["exact"],
                "paged_over_padded": counts["paged"] / counts["padded"]}}) + "\n")
    Path(config["details"]).write_text(json.dumps(
        {"after_load": loaded, "rounds": rounds, "predicted": PREDICTED,
         "budget": {"blocks": BLOCKS, "block_size": BLOCK_SIZE, "slots": SLOTS,
                    "payload_bytes": SLOTS * 114_688}}, indent=1))
    for arm in PREDICTED:
        seen = {round_["scans"][arm]["resident"] for round_ in rounds}
        if len(seen) != 1:
            raise RuntimeError(f"{arm} resident counts differ between scans: {sorted(seen)}")


def run(args):
    from scripts import b1_run_support as support

    samples = Path(os.environ["BELLOWS_SAMPLES"])  # set by scripts/measurement.py
    run_dir = samples.parent
    work = run_dir / "work"
    work.mkdir()
    config = work / "b3.json"
    config.write_text(json.dumps({"model_dir": str(args.model_dir), "samples": str(samples),
                                  "details": str(run_dir / "details.json")}))
    root = Path(__file__).resolve().parents[1]
    evidence = run_dir / "parties" / "B3"
    process = support.launch_party(root, "bench.b3:party_entry", [str(config)], evidence=evidence,
                                   backend="mem_efficient", dtype="bf16", cuda_visible_devices="0")
    support.finish_party(process, evidence, backend="mem_efficient", dtype="bf16")
    details = json.loads((run_dir / "details.json").read_text())
    counts = {arm: details["rounds"][-1]["scans"][arm]["resident"] for arm in PREDICTED}
    print(json.dumps({"resident": counts, "predicted": PREDICTED}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
