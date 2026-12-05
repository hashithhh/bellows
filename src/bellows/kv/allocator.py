"""The KV pool: fixed-size blocks in one preallocated tensor pair, and the free list.

Spec: docs/specs/kv-allocator.md. ADR-002: memory is handed out in blocks, so a sequence holds
only the blocks it has written, instead of a buffer padded to max context. ADR-011: 16 tokens
per block. This module knows nothing about sequences; the block table (2.2) does.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch

from bellows.model.qwen3 import Qwen3Config


def kv_bytes_per_token(config: Qwen3Config, dtype: torch.dtype) -> int:
    element = torch.empty((), dtype=dtype).element_size()
    return 2 * config.num_hidden_layers * config.num_key_value_heads * config.head_dim * element


def blocks_for_budget(budget_bytes: int, config: Qwen3Config, block_size: int,
                      dtype: torch.dtype) -> int:
    return budget_bytes // (block_size * kv_bytes_per_token(config, dtype))


class OutOfBlocks(Exception):
    pass


class BlockAllocator:
    def __init__(self, num_blocks: int):
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be at least 1, got {num_blocks}")
        self.num_blocks = num_blocks
        # A stack popped from the end: reversed so a fresh allocator hands out 0, 1, 2, ...,
        # which makes block ids in logs and test failures easy to read.
        self._free = list(range(num_blocks - 1, -1, -1))
        # Kept beside the stack so a double free is caught in O(1). A block freed twice would
        # sit on the stack twice and later go to two sequences that overwrite each other's KV.
        self._live = [False] * num_blocks

    @property
    def num_free(self) -> int:
        return len(self._free)

    def allocate(self, n: int) -> list[int]:
        if n < 0:
            raise ValueError(f"cannot allocate {n} blocks")
        if n > len(self._free):
            raise OutOfBlocks(f"{n} blocks requested, {len(self._free)} free")
        ids = [self._free.pop() for _ in range(n)]
        for b in ids:
            self._live[b] = True
        return ids

    def free(self, block_ids: Iterable[int]) -> None:
        ids = list(block_ids)
        # Check everything before touching anything, so a bad call leaves the state as it was.
        if len(set(ids)) != len(ids):
            raise ValueError(f"block ids repeated in one free: {ids}")
        for b in ids:
            if not 0 <= b < self.num_blocks:
                raise ValueError(f"block {b} is outside [0, {self.num_blocks})")
            if not self._live[b]:
                raise ValueError(f"block {b} is already free")
        for b in ids:
            self._live[b] = False
            self._free.append(b)


class KVPool:
    def __init__(self, config: Qwen3Config, num_blocks: int, *, block_size: int = 16,
                 dtype: torch.dtype, device: torch.device | str):
        if block_size < 1:
            raise ValueError(f"block_size must be at least 1, got {block_size}")
        self.config = config
        self.block_size = block_size
        self.allocator = BlockAllocator(num_blocks)
        # Block on dim 1, so gathering a sequence's blocks for one layer is a single index
        # (ADR-012). Allocated once: the pool never grows, which is what makes B3's budget equal.
        shape = (config.num_hidden_layers, num_blocks, config.num_key_value_heads, block_size,
                 config.head_dim)
        self.k = torch.empty(shape, dtype=dtype, device=device)
        self.v = torch.empty(shape, dtype=dtype, device=device)

    @property
    def nbytes(self) -> int:
        return self.k.nbytes + self.v.nbytes
