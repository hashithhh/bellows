"""A sequence's KV in pool blocks, found through its block table (step 2.2).

Spec: docs/specs/kv-block-table.md. The model talks to this through the same five calls as the
Phase 1 contiguous cache (reserve, past, write, advance, len), so attention code is unchanged.
ADR-012: `past` gathers the blocks into one contiguous tensor and SDPA runs on that, which costs a
copy per layer per step but keeps the arithmetic identical to the contiguous cache.
"""

from __future__ import annotations

import torch

from bellows.kv.allocator import KVPool


def slot(position: int, block_size: int) -> tuple[int, int]:
    return position // block_size, position % block_size


class PagedKVCache:
    def __init__(self, pool: KVPool, max_len: int):
        if max_len < 1:
            raise ValueError(f"max_len must be at least 1, got {max_len}")
        self.pool = pool
        self.max_len = max_len
        self.block_ids: list[int] = []
        self.length = 0

    def __len__(self) -> int:
        return self.length

    def reserve(self, t: int) -> None:
        if self.length + t > self.max_len:
            raise ValueError(f"cache holds {self.length} of {self.max_len} tokens; "
                             f"{t} more do not fit")
        bs = self.pool.block_size
        needed = -(-(self.length + t) // bs) - len(self.block_ids)
        # Exactly the blocks the new tokens need, no spare one: B3 counts what this holds.
        # allocate is all-or-nothing, so OutOfBlocks leaves the table and the pool as they were.
        self.block_ids += self.pool.allocator.allocate(max(needed, 0))

    def past(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.length
        index = torch.tensor(self.block_ids[:-(-n // self.pool.block_size)] if n else [],
                             dtype=torch.long, device=self.pool.k.device)
        return self._gather(self.pool.k[layer], index, n), self._gather(self.pool.v[layer], index, n)

    @staticmethod
    def _gather(blocks: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
        # [blocks, kv_heads, bs, D] → [kv_heads, blocks·bs, D], then drop the unwritten tail of
        # the last block.
        g = blocks[index]
        return g.permute(1, 0, 2, 3).reshape(g.shape[1], -1, g.shape[3])[:, :n]

    def write(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> None:
        t = k.shape[1]
        bs = self.pool.block_size
        positions = torch.arange(self.length, self.length + t)
        blocks = torch.tensor(self.block_ids, dtype=torch.long)[positions // bs]
        offsets = positions % bs
        dev = self.pool.k.device
        blocks, offsets = blocks.to(dev), offsets.to(dev)
        # Two index tensors split by a slice: the indexed result is [t, kv_heads, D].
        self.pool.k[layer][blocks, :, offsets] = k.transpose(0, 1)
        self.pool.v[layer][blocks, :, offsets] = v.transpose(0, 1)

    def advance(self, t: int) -> None:
        self.length += t

    def release(self) -> None:
        self.pool.allocator.free(self.block_ids)
        self.block_ids = []
        self.length = 0
