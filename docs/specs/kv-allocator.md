# Spec: `src/bellows/kv/allocator.py` (Phase 2 step 2.1, owner: Hashith)

Contract, not design. Proposed 2026-12-05 by the Integrator, before the module existed. Hashith may
change any signature; the tests change with it in the same commit.

ADR-002: KV lives in fixed-size blocks in one preallocated pool, not in one padded buffer per
sequence. ADR-011: block size 16 tokens. This module owns the pool tensors and decides which
blocks are free. It does not know about sequences, positions or attention: the block table (2.2)
maps a sequence's positions to blocks, and prefix sharing with refcounts comes in 2.5.

## Interface (signatures only)

```python
def kv_bytes_per_token(config: Qwen3Config, dtype: torch.dtype) -> int: ...
def blocks_for_budget(budget_bytes: int, config: Qwen3Config, block_size: int,
                      dtype: torch.dtype) -> int: ...

class OutOfBlocks(Exception): ...

class BlockAllocator:
    def __init__(self, num_blocks: int): ...
    num_blocks: int
    @property
    def num_free(self) -> int: ...
    def allocate(self, n: int) -> list[int]: ...
    def free(self, block_ids: Iterable[int]) -> None: ...

class KVPool:
    def __init__(self, config: Qwen3Config, num_blocks: int, *, block_size: int = 16,
                 dtype: torch.dtype, device: torch.device | str): ...
    config: Qwen3Config
    block_size: int
    allocator: BlockAllocator
    k: torch.Tensor   # (num_hidden_layers, num_blocks, num_key_value_heads, block_size, head_dim)
    v: torch.Tensor   # same shape, dtype and device as k
    @property
    def nbytes(self) -> int: ...
```

## Semantics

- `kv_bytes_per_token` = 2 (K and V) × layers × KV heads × head_dim × element size.
  `blocks_for_budget` = ⌊budget / (block_size × that)⌋. B3 uses these numbers
  (bench/prereg/B3.md §2).
- Block ids are integers in `[0, num_blocks)`. A block is either free or allocated, never both.
- `allocate(n)` returns `n` distinct free ids and marks them allocated. All or nothing: if fewer
  than `n` are free it raises `OutOfBlocks` and changes nothing. `n = 0` returns `[]`; `n < 0`
  raises `ValueError`.
- `free(ids)` returns allocated blocks to the free list. All or nothing: an id that is out of
  range, already free, or repeated within the call raises `ValueError` and changes nothing.
  Catching a double free here is the point: a block freed twice would later be handed to two
  sequences, which then overwrite each other's KV, a silent B1 failure.
- Order is deterministic: the same sequence of calls returns the same ids. A fresh allocator
  hands out `0, 1, 2, …`.
- `KVPool` allocates `k` and `v` once, at construction, and never again; their contents are
  unspecified until written. The layout keeps one block's keys for one layer contiguous per head
  (`k[layer, block]` is `(kv_heads, block_size, head_dim)`), so the gather in ADR-012 is one
  index on dim 1. `nbytes` = bytes of `k` plus `v` = `num_blocks × block_size × kv_bytes_per_token`.
- Constructors raise `ValueError` for `num_blocks < 1` or `block_size < 1`.

## Invariants and the tests that hold them (`tests/contract/test_kv_allocator.py`)

| # | Invariant | Test |
|---|---|---|
| K1 | Fresh allocator: all free; hands out 0, 1, 2, … | `test_k1_fresh_allocator` |
| K2 | `allocate` beyond `num_free` raises `OutOfBlocks`, state unchanged | `test_k2_allocate_all_or_nothing` |
| K3 | `n = 0` gives `[]`; `n < 0` raises | `test_k3_allocate_edge_counts` |
| K4 | Out-of-range, double and repeated frees raise, state unchanged | `test_k4_bad_free_changes_nothing` |
| K5 | Random allocate/free sequence: no id live twice, `num_free` always consistent, everything allocatable after freeing all | `test_k5_random_sequence` |
| K6 | Same calls → same ids | `test_k6_deterministic` |
| K7 | Qwen3-0.6B bf16: 114,688 B/token; 2 GiB → 1,170 blocks (B3) | `test_k7_budget_arithmetic` |
| K8 | Pool tensors: shape, dtype, device, `nbytes` | `test_k8_pool_tensors` |
| K9 | Bad sizes raise | `test_k9_bad_sizes` |

## Not in 2.1

Block tables and position → slot mapping (2.2), eviction (2.3), refcounts and prefix hashing (2.5).
