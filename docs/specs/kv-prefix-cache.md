# Spec: `src/bellows/kv/prefix_cache.py` (Phase 2 steps 2.5 and 2.3, owner: Hashith)

Contract, not design. Proposed 2026-12-06 by the Integrator, before the module existed. Hashith may
change any signature; the tests change with it in the same commit.

Step 2.5: requests with a common prefix share KV blocks. Step 2.3, as redefined on 2026-12-06
(Progress Log): when the pool runs out, evict cached blocks no sequence is using, least recently
used first. Preempting running sequences stays in Phase 3 (3.3, ADR-013).

## Why sharing is safe

A block's KV depends on its own tokens **and every token before it** (attention in the lower
layers mixes them in). So a block is identified by its tokens plus the identity of the block
before it, a chain. Only **full** blocks are shared: a sequence that reuses `m` blocks starts
writing at position `m × block_size`, which is the start of a fresh block, so it never writes
into a shared block and no copy-on-write is needed. At least the last prompt token is always
recomputed, because its logits are needed: a prompt of `p` tokens can reuse at most
`⌊(p − 1) / block_size⌋` blocks.

## Interface (signatures only)

```python
class PrefixCache:
    def __init__(self, allocator: BlockAllocator, block_size: int): ...
    def allocate(self, n: int) -> list[int]: ...       # evicting if needed; all or nothing
    def match(self, token_ids: Sequence[int]) -> list[int]: ...  # reused blocks, each +1 ref
    def register(self, block_ids: Sequence[int], token_ids: Sequence[int]) -> None: ...
    def release(self, block_ids: Sequence[int]) -> None: ...     # −1 ref each
    def clear(self) -> None: ...                       # evict every unreferenced cached block
    @property
    def num_cached(self) -> int: ...                   # blocks with a key
    @property
    def num_evictable(self) -> int: ...                # cached and unreferenced
    evictions: int                                      # cumulative
    def cached_blocks(self) -> set[int]: ...            # for checks and tests
    def evictable_blocks(self) -> set[int]: ...
```

`PagedKVCache(pool, max_len, prefix=None)` gains `adopt(block_ids)` (start from reused blocks:
`len = len(block_ids) × block_size`) and, when `prefix` is given, takes blocks from
`prefix.allocate` and gives them back through `prefix.release`.

`Engine(..., kv_pool=pool, prefix_cache=True)` matches each prompt, registers the request's full
blocks when it ends, and counts reused blocks in `engine.stats["prefix_hit_blocks"]` (cumulative).
Per request it records `prefix_hits_per_request` and `prefix_evictions_per_request` (cached
blocks evicted by that request's allocations).
`Engine.clear_prefix_cache()` runs `clear()` on the engine thread and returns when done.

## Semantics

- Every block handed out by `allocate` or `match` holds one reference per user. `release` drops
  one; at zero a cached block becomes evictable (most recently used end of the LRU) and an
  uncached block goes back to the allocator's free list.
- `match(ids)` walks full blocks of `ids[:-1]` from the start and stops at the first miss.
- `register(block_ids, ids)`: `ids` are the tokens whose KV the blocks hold, in order; each full
  block gets the key (parent key, its tokens). A key already held by another block is left alone
  (the duplicate stays uncached and is freed on release). Registering a block twice is harmless.
- `allocate(n)` when the free list is short evicts least recently used evictable blocks until
  `n` are free, then allocates. If free + evictable < n: `OutOfBlocks`, nothing changes.
- Keys are exact (no hashing of token ids into a fixed width), so two different prefixes can never
  collide. Evicting a block makes every block chained after it unreachable; they are evicted in
  their own LRU turn.

## Invariants and the tests that hold them (`tests/contract/test_kv_prefix_cache.py`)

| # | Invariant | Test |
|---|---|---|
| C1 | Shared prefix: second request reuses exactly the full blocks of `ids[:-1]` | `test_c1_match_full_blocks_only` |
| C2 | Chain: same block tokens after a different prefix do not match | `test_c2_parent_matters` |
| C3 | Refcounts: a referenced block is never evicted or freed; release order does not matter | `test_c3_refcounts` |
| C4 | LRU eviction under pressure; all or nothing; counts `evictions` | `test_c4_lru_eviction` |
| C5 | `clear` empties evictable blocks only | `test_c5_clear` |
| C6 | Warm request logits bit-identical to the cold run (CPU fp32), and a reused block is never written | `test_c6_warm_equals_cold` |
| C7 | Engine: cache on/off give the same tokens; hit counter; pool and refs consistent after each request; clear | `test_c7_engine_prefix` |
| C8 | Random workload: no block referenced and free at once; free + cached + live = pool | `test_c8_random_accounting` |
| C9 | Engine with a pool too small for every prompt: evictions happen, outputs stay the oracle's, warm hits unchanged, per-request evictions sum to the total, no leak | `test_c9_engine_under_eviction` |

## Not in 2.5

Sharing between sequences running at the same time (Phase 3 batching), preemption (3.3),
cache-aware scheduling.
