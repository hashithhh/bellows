"""Replay a B1 prefix-cache run's block traffic on CPU and count LRU evictions (step 2.3).

Runs before 2026-12-06's eviction counter did not record evictions. The block traffic is a pure
function of the token streams, so this replays it through the real PrefixCache and
PagedKVCache (no model, no KV values): per request match, reserve the prompt plus 127 generated
tokens (the last of 128 is never fed back), register, release. It checks the replay against the
run's recorded hit counts, which must match for every request, then reports the evictions.

    PYTHONPATH=src python -m scripts.replay_prefix_blocks RUN_DIR --model-dir DIR
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from bellows.kv.allocator import BlockAllocator
from bellows.kv.block_table import PagedKVCache
from bellows.kv.prefix_cache import PrefixCache

GATE = Path(__file__).resolve().parents[1] / "docs/prereg/b1/gate.jsonl"
NEW_TOKENS = 128


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    run = json.loads((args.run_dir / "b1.json").read_text())
    kv = run["kv_cache"]
    if not kv.get("prefix_cache"):
        raise ValueError(f"{args.run_dir} is not a prefix-cache run")
    cold_tokens = {p["prompt"]: p["e_tokens"] for p in run["prompts"]}
    captures = {(c["prompt"], c["ignore_eos"]): c
                for c in json.loads((args.run_dir / "captures.json").read_text())}
    from scripts import b1_gpu

    pool = SimpleNamespace(allocator=BlockAllocator(kv["blocks"]), block_size=kv["block_size"])
    prefix = PrefixCache(pool.allocator, kv["block_size"])
    hits, evictions = [], []
    for gate in map(json.loads, GATE.read_text().splitlines()):
        ids = tok.encode(gate["prompt"], add_special_tokens=False).ids
        warm = b1_gpu.parse_capture(captures[gate["prompt"], False], b1_gpu.VOCAB_SIZE)
        for generated in (cold_tokens[gate["id"]], warm):
            before = prefix.evictions
            cache = PagedKVCache(pool, len(ids) + NEW_TOKENS, prefix=prefix)
            reused = prefix.match(ids)
            cache.adopt(reused)
            hits.append(len(reused))
            # A warm stream that stopped at EOS holds fewer tokens than the full 127.
            n = len(ids) + min(len(generated), NEW_TOKENS) - 1 - len(cache)
            cache.reserve(n)
            cache.advance(n)
            prefix.register(cache.block_ids, (ids + generated)[:len(cache)])
            cache.release()
            evictions.append(prefix.evictions - before)
    recorded = [x for h in run["prefix_hits"] for x in (h["cold"], h["warm"])]
    out = {"run": str(args.run_dir), "pool_blocks": kv["blocks"], "requests": len(hits),
           "replayed_hits_equal_recorded": hits == recorded,
           "evictions_total": sum(evictions),
           "requests_with_evictions": sum(1 for e in evictions if e),
           "evictions_per_request": evictions}
    print(json.dumps({k: v for k, v in out.items() if k != "evictions_per_request"}))
    return 0 if out["replayed_hits_equal_recorded"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
