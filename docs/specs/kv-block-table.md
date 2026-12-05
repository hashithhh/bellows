# Spec: `src/bellows/kv/block_table.py` and the cache protocol (Phase 2 step 2.2, owner: Hashith)

Contract, not design. Proposed 2026-12-06 by the Integrator, before the module existed. Hashith may
change any signature; the tests change with it in the same commit.

Step 2.2: a block table per sequence, and attention reads through it. ADR-012: attention gathers
the sequence's blocks into one contiguous tensor, then runs the same SDPA as Phase 1. That copy is
slow (B6 will show how slow) but it means the attention arithmetic is unchanged, so the paged path
must give the **same bits** as the contiguous cache. That is the test that matters here; B1@1 on
GPU through the paged path is the measurement that confirms it.

## The cache protocol (used by `Qwen3.forward`)

Both caches, the Phase 1 contiguous `KVCache` and `PagedKVCache`, provide:

```python
max_len: int
def __len__(self) -> int: ...                      # tokens held
def reserve(self, t: int) -> None: ...             # make room for t more tokens, before compute
def past(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]: ...  # [kv_heads, len, D] each
def write(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> None: ...  # [kv_heads, t, D] at len … len+t-1
def advance(self, t: int) -> None: ...             # len += t, after every layer is written
```

`forward` calls `reserve(t)` before any compute, `past(i)` per layer, then `write(i, …)` for every
layer and one `advance(t)` only after all layers succeeded, so a failed forward leaves the length
unchanged (model spec F1, F2).

## `block_table.py` (signatures only)

```python
def slot(position: int, block_size: int) -> tuple[int, int]: ...   # (block index, offset)

class PagedKVCache:
    def __init__(self, pool: KVPool, max_len: int): ...
    pool: KVPool
    block_ids: list[int]          # the block table: entry j holds positions j*bs … j*bs+bs-1
    # plus the cache protocol above
    def release(self) -> None: ...
```

## Semantics

- Position `p` lives in block `block_ids[p // block_size]` at offset `p % block_size`.
- `reserve(t)`: if `len + t > max_len`, `ValueError`. Otherwise allocate exactly
  `ceil((len + t) / block_size) − len(block_ids)` blocks from the pool (never more: no lookahead
  block, B3 §4). If the pool has too few, `OutOfBlocks`. Either way a failed `reserve` changes
  nothing: not the length, not the table, not the pool.
- `past(layer)` returns keys and values for positions `0 … len-1` in order, as
  `[kv_heads, len, head_dim]`, whatever the block ids are.
- `release()` returns every block to the pool and empties the table; the cache then holds 0
  tokens. Calling it again does nothing.
- Two caches on one pool never share a block (until 2.5) and never change each other's KV.

## Engine

`Engine(model, *, max_len, eos_ids, kv_pool=None)`. With a pool, each request gets a
`PagedKVCache(pool, len(prompt) + max_new_tokens)` and releases it when the request ends, on every
path: length, EOS, error, cancel. Without a pool the engine behaves exactly as in Phase 1, so the
sequential baseline stays runnable (project rule). One request at a time is unchanged (Phase 3).

## Invariants and the tests that hold them (`tests/contract/test_kv_block_table.py`)

| # | Invariant | Test |
|---|---|---|
| P1 | `slot` arithmetic, including the block edges | `test_p1_slot` |
| P2 | For every chunking of M2, paged logits are bit-identical to the contiguous cache's (CPU, fp32, block size 4, scattered block ids) | `test_p2_paged_equals_contiguous` |
| P3 | After each forward, the table holds exactly ⌈len / bs⌉ blocks | `test_p3_no_lookahead` |
| P4 | `reserve` past `max_len` or past the pool raises and changes nothing | `test_p4_failed_reserve_changes_nothing` |
| P5 | Two sequences interleaved step by step on one pool each match their solo run bit for bit | `test_p5_interleaved_sequences` |
| P6 | `release` frees every block, twice is harmless | `test_p6_release` |
| P7 | Engine with a pool: same tokens as without; pool fully free after length, EOS, error | `test_p7_engine_paged` |

## Not in 2.2

Eviction when the pool runs out (2.3), batching several sequences in one forward (Phase 3),
prefix sharing (2.5).
