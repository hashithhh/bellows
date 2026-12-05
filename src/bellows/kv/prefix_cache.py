"""Prefix caching (2.5) and eviction of unused cached blocks (2.3).

Spec: docs/specs/kv-prefix-cache.md. A full block's KV depends on its tokens and on every token
before it, so a block is keyed by (key of the previous block, its own tokens): a chain. Keys are
exact, not hashed to a fixed width, so two different prefixes can never collide and hand a
request someone else's KV. Only full blocks are shared, and a reusing sequence starts writing at
a fresh block, so a shared block is never written again.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence

from bellows.kv.allocator import BlockAllocator, OutOfBlocks


class PrefixCache:
    def __init__(self, allocator: BlockAllocator, block_size: int):
        self.allocator = allocator
        self.block_size = block_size
        self._refs: dict[int, int] = {}            # block → users, for every block handed out
        # A key is (parent's serial, the block's tokens). Serials are never reused, so a key that
        # names an evicted parent can never match a new block by accident.
        self._block_of: dict[tuple, int] = {}      # key → cached block
        self._key_of: dict[int, tuple] = {}        # cached block → key
        self._serial_of: dict[int, int] = {}       # cached block → its serial
        self._next_serial = 1
        self._lru: OrderedDict[int, None] = OrderedDict()  # unreferenced cached blocks, oldest first
        self.evictions = 0

    @property
    def num_cached(self) -> int:
        return len(self._key_of)

    @property
    def num_evictable(self) -> int:
        return len(self._lru)

    def cached_blocks(self) -> set[int]:
        return set(self._key_of)

    def evictable_blocks(self) -> set[int]:
        return set(self._lru)

    def allocate(self, n: int) -> list[int]:
        if n > self.allocator.num_free + len(self._lru):
            raise OutOfBlocks(f"{n} blocks requested, {self.allocator.num_free} free and "
                              f"{len(self._lru)} evictable")
        while self.allocator.num_free < n:  # 2.3: least recently used first
            block, _ = self._lru.popitem(last=False)
            self._forget(block)
            self.allocator.free([block])
            self.evictions += 1
        blocks = self.allocator.allocate(n)
        for b in blocks:
            self._refs[b] = 1
        return blocks

    def _keys(self, token_ids: Sequence[int]):
        """Yield (block index, key) for each full block, following the cached chain. A key is
        only known while its parent is cached, so the walk stops at the first unknown parent."""
        parent = 0
        for j in range(len(token_ids) // self.block_size):
            key = (parent, tuple(token_ids[j * self.block_size:(j + 1) * self.block_size]))
            yield j, key
            block = self._block_of.get(key)
            if block is None:
                return
            parent = self._serial_of[block]

    def match(self, token_ids: Sequence[int]) -> list[int]:
        # ids[:-1]: the last prompt token is always recomputed, because its logits are needed.
        found = []
        for _, key in self._keys(token_ids[:-1]):
            block = self._block_of.get(key)
            if block is None:
                break
            found.append(block)
        for b in found:
            if self._refs.get(b, 0) == 0:
                self._lru.pop(b)
            self._refs[b] = self._refs.get(b, 0) + 1
        return found

    def register(self, block_ids: Sequence[int], token_ids: Sequence[int]) -> None:
        full = len(token_ids) // self.block_size
        if full > len(block_ids):
            raise ValueError(f"{len(token_ids)} tokens need {full} full blocks, "
                             f"got {len(block_ids)}")
        for j, key in self._keys(token_ids):
            block = block_ids[j]
            holder = self._block_of.get(key)
            if holder is None and block not in self._key_of:
                self._block_of[key] = block
                self._key_of[block] = key
                self._serial_of[block] = self._next_serial
                self._next_serial += 1
            elif holder != block:
                return  # another block holds this prefix; the chain continues from that one only

    def release(self, block_ids: Sequence[int]) -> None:
        for b in block_ids:
            if self._refs.get(b, 0) < 1:
                raise ValueError(f"block {b} released more often than it was handed out")
        for b in block_ids:
            self._refs[b] -= 1
            if self._refs[b] == 0:
                del self._refs[b]
                if b in self._key_of:
                    self._lru[b] = None  # most recently used end
                else:
                    self.allocator.free([b])

    def clear(self) -> None:
        while self._lru:
            block, _ = self._lru.popitem(last=False)
            self._forget(block)
            self.allocator.free([block])

    def _forget(self, block: int) -> None:
        del self._block_of[self._key_of.pop(block)]
        del self._serial_of[block]
