"""Contract tests for kv/allocator.py (docs/specs/kv-allocator.md)."""

import random

import pytest
import torch

from bellows.kv.allocator import (
    BlockAllocator,
    KVPool,
    OutOfBlocks,
    blocks_for_budget,
    kv_bytes_per_token,
)
from bellows.model.qwen3 import Qwen3Config

# Qwen3-0.6B's config.json at c1899de (Architecture: 28 layers, 8 KV heads, head_dim 128).
QWEN3_06B = Qwen3Config(
    vocab_size=151936, hidden_size=1024, intermediate_size=3072, num_hidden_layers=28,
    num_attention_heads=16, num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-6,
    rope_theta=1_000_000.0, max_position_embeddings=40960, tie_word_embeddings=True,
)
TINY = Qwen3Config(
    vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=8, rms_norm_eps=1e-6,
    rope_theta=10_000.0, max_position_embeddings=128, tie_word_embeddings=True,
)

def test_k1_fresh_allocator():
    a = BlockAllocator(5)
    assert a.num_blocks == 5 and a.num_free == 5
    assert a.allocate(3) == [0, 1, 2]
    assert a.num_free == 2
    assert a.allocate(2) == [3, 4]

def test_k2_allocate_all_or_nothing():
    a = BlockAllocator(4)
    a.allocate(3)
    with pytest.raises(OutOfBlocks):
        a.allocate(2)
    assert a.num_free == 1
    assert a.allocate(1) == [3]
    with pytest.raises(OutOfBlocks):
        a.allocate(1)

def test_k3_allocate_edge_counts():
    a = BlockAllocator(2)
    assert a.allocate(0) == []
    with pytest.raises(ValueError):
        a.allocate(-1)
    assert a.num_free == 2

@pytest.mark.parametrize("bad", [[7], [-1], [2], [0, 0], [0, 2]])
def test_k4_bad_free_changes_nothing(bad):
    a = BlockAllocator(4)
    a.allocate(2)  # 0 and 1 live; 2 and 3 free
    with pytest.raises(ValueError):
        a.free(bad)
    assert a.num_free == 2
    a.free([0, 1])  # both still live: the failed call freed neither
    assert a.num_free == 4
    with pytest.raises(ValueError):
        a.free([1])  # double free

def test_k5_random_sequence():
    rng = random.Random(0)
    a = BlockAllocator(37)
    live: set[int] = set()
    for _ in range(2000):
        if rng.random() < 0.5:
            n = rng.randint(0, 8)
            if n > a.num_free:
                with pytest.raises(OutOfBlocks):
                    a.allocate(n)
            else:
                got = a.allocate(n)
                assert len(set(got)) == n and not (set(got) & live)
                assert all(0 <= b < 37 for b in got)
                live |= set(got)
        elif live:
            out = rng.sample(sorted(live), rng.randint(1, len(live)))
            a.free(out)
            live -= set(out)
        assert a.num_free == 37 - len(live)
    a.free(live)
    assert sorted(a.allocate(37)) == list(range(37))

def test_k6_deterministic():
    def run():
        a = BlockAllocator(10)
        x = a.allocate(4)
        a.free([x[1], x[3]])
        return x, a.allocate(5)
    assert run() == run()

def test_k7_budget_arithmetic():
    assert kv_bytes_per_token(QWEN3_06B, torch.bfloat16) == 114_688
    assert kv_bytes_per_token(QWEN3_06B, torch.float32) == 229_376
    assert blocks_for_budget(2 * 1024**3, QWEN3_06B, 16, torch.bfloat16) == 1170
    assert blocks_for_budget(1_835_007, QWEN3_06B, 16, torch.bfloat16) == 0

def test_k8_pool_tensors():
    pool = KVPool(TINY, 6, block_size=4, dtype=torch.float32, device="cpu")
    shape = (2, 6, 2, 4, 8)
    assert pool.k.shape == shape and pool.v.shape == shape
    assert pool.k.dtype == pool.v.dtype == torch.float32
    assert pool.k.device.type == pool.v.device.type == "cpu"
    assert pool.k.data_ptr() != pool.v.data_ptr()
    assert pool.block_size == 4 and pool.config is TINY
    assert pool.allocator.num_blocks == 6 and pool.allocator.num_free == 6
    assert pool.nbytes == 6 * 4 * kv_bytes_per_token(TINY, torch.float32)
    assert KVPool(TINY, 3, dtype=torch.bfloat16, device="cpu").block_size == 16  # ADR-011

@pytest.mark.parametrize("n", [0, -3])
def test_k9_bad_sizes(n):
    with pytest.raises(ValueError):
        BlockAllocator(n)
    with pytest.raises(ValueError):
        KVPool(TINY, n, dtype=torch.float32, device="cpu")
    with pytest.raises(ValueError):
        KVPool(TINY, 2, block_size=n, dtype=torch.float32, device="cpu")
