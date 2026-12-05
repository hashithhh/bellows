"""Contract tests for kv/block_table.py and the cache protocol (docs/specs/kv-block-table.md)."""

import time

import pytest
from support import require_module

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")
qwen3 = require_module("bellows.model.qwen3")
engine_mod = require_module("bellows.engine")
from bellows.kv.allocator import KVPool, OutOfBlocks  # noqa: E402
from bellows.kv.block_table import PagedKVCache, slot  # noqa: E402

BS = 4  # small, so 40 tokens cross ten block edges


def ids(xs):
    return torch.tensor(xs, dtype=torch.long)


@pytest.fixture(scope="module")
def model(tiny_checkpoint):
    return qwen3.load(tiny_checkpoint, dtype=torch.float32, device="cpu")


@pytest.fixture(scope="module")
def sequence():
    g = torch.Generator().manual_seed(7)
    return torch.randint(0, 500, (40,), generator=g).tolist()


def scattered_pool(model, num_blocks=40):
    """A pool whose free list no longer hands out 0, 1, 2, …, so table order != id order."""
    pool = KVPool(model.config, num_blocks, block_size=BS, dtype=model.dtype, device="cpu")
    taken = pool.allocator.allocate(12)
    pool.allocator.free(taken[::2])
    return pool


def run(model, cache, sequence, chunks):
    out, start = [], 0
    for n in chunks:
        out.append(model(ids(sequence[start:start + n]), cache, all_logits=True))
        start += n
    return torch.cat(out)


def test_p1_slot():
    assert slot(0, 16) == (0, 0)
    assert slot(15, 16) == (0, 15)
    assert slot(16, 16) == (1, 0)
    assert slot(33, 16) == (2, 1)
    assert slot(7, 4) == (1, 3)


@pytest.mark.parametrize(
    "chunks", [[40], [20] + [1] * 20, [7, 13] + [1] * 20, [1] * 40],
    ids=["one-shot", "prefill20-then-decode", "two-chunk-prefill", "all-decode"])
def test_p2_paged_equals_contiguous(model, sequence, chunks):
    expected = run(model, model.new_cache(40), sequence, chunks)
    cache = PagedKVCache(scattered_pool(model), max_len=40)
    got = run(model, cache, sequence, chunks)
    assert cache.block_ids != sorted(cache.block_ids)  # the test really is scattered
    assert torch.equal(got, expected)


def test_p3_no_lookahead(model, sequence):
    cache = PagedKVCache(scattered_pool(model), max_len=40)
    start = 0
    for n in [7, 13, 1, 1, 1, 1, 16]:
        model(ids(sequence[start:start + n]), cache)
        start += n
        assert len(cache) == start
        assert len(cache.block_ids) == -(-start // BS)


def test_p4_failed_reserve_changes_nothing(model, sequence):
    pool = KVPool(model.config, 3, block_size=BS, dtype=model.dtype, device="cpu")
    cache = PagedKVCache(pool, max_len=20)
    model(ids(sequence[:5]), cache)  # 2 blocks
    before = (len(cache), list(cache.block_ids), pool.allocator.num_free)
    with pytest.raises(ValueError):
        model(ids(sequence[5:21]), cache)  # 21 > max_len
    assert (len(cache), list(cache.block_ids), pool.allocator.num_free) == before
    with pytest.raises(OutOfBlocks):
        model(ids(sequence[5:14]), cache)  # needs 4 blocks, pool has 3
    assert (len(cache), list(cache.block_ids), pool.allocator.num_free) == before
    model(ids(sequence[5:12]), cache)  # 12 tokens = 3 blocks still fits
    assert len(cache) == 12 and pool.allocator.num_free == 0


def test_p5_interleaved_sequences(model, sequence):
    a_seq, b_seq = sequence[:23], sequence[17:40]
    solo_a = run(model, model.new_cache(23), a_seq, [9] + [1] * 14)
    solo_b = run(model, model.new_cache(23), b_seq, [5] + [1] * 18)
    pool = scattered_pool(model)
    a, b = PagedKVCache(pool, 23), PagedKVCache(pool, 23)
    out_a = [model(ids(a_seq[:9]), a, all_logits=True)]
    out_b = [model(ids(b_seq[:5]), b, all_logits=True)]
    ia, ib = 9, 5
    while ia < 23 or ib < 23:
        if ib < 23:
            out_b.append(model(ids(b_seq[ib:ib + 1]), b, all_logits=True))
            ib += 1
        if ia < 23:
            out_a.append(model(ids(a_seq[ia:ia + 1]), a, all_logits=True))
            ia += 1
    assert not set(a.block_ids) & set(b.block_ids)
    assert torch.equal(torch.cat(out_a), solo_a)
    assert torch.equal(torch.cat(out_b), solo_b)


def test_p6_release(model, sequence):
    pool = scattered_pool(model)
    free0 = pool.allocator.num_free
    cache = PagedKVCache(pool, 40)
    model(ids(sequence[:30]), cache)
    assert pool.allocator.num_free == free0 - 8
    cache.release()
    assert pool.allocator.num_free == free0 and cache.block_ids == [] and len(cache) == 0
    cache.release()
    assert pool.allocator.num_free == free0


def drain(request, timeout=30):
    tokens = []
    while True:
        event = request.events.get(timeout=timeout)
        if isinstance(event, engine_mod.Done):
            return tokens, event
        tokens.append(event.token_id)


def test_p7_engine_paged(lively_checkpoint, lively_cases):
    lively = qwen3.load(lively_checkpoint, dtype=torch.float32)
    pool = KVPool(lively.config, 64, block_size=BS, dtype=lively.dtype, device="cpu")
    paged = engine_mod.Engine(lively, max_len=128, eos_ids=(), kv_pool=pool)
    plain = engine_mod.Engine(lively, max_len=128, eos_ids=())
    paged.start()
    plain.start()
    try:
        for prompt, expected in lively_cases:
            got, done = drain(paged.submit(prompt, len(expected), ignore_eos=True))
            want, _ = drain(plain.submit(prompt, len(expected), ignore_eos=True))
            assert got == want == expected and done.reason == "length"
            assert pool.allocator.num_free == 64
        # EOS path: stop on the first token, whatever it is.
        prompt, expected = lively_cases[0]
        eos = engine_mod.Engine(lively, max_len=128, eos_ids={expected[0]}, kv_pool=pool)
        eos.start()
        try:
            got, done = drain(eos.submit(prompt, 8))
            assert done.reason == "eos" and got == expected[:1]
        finally:
            eos.stop()
        assert pool.allocator.num_free == 64
        # Error path: a pool too small for the prompt fails the request, not the engine.
        tiny = KVPool(lively.config, 1, block_size=BS, dtype=lively.dtype, device="cpu")
        small = engine_mod.Engine(lively, max_len=128, eos_ids=(), kv_pool=tiny)
        small.start()
        try:
            _, done = drain(small.submit(list(range(9)), 2))
            assert done.reason == "error" and "OutOfBlocks" in done.error
            time.sleep(0.05)
            assert tiny.allocator.num_free == 1 and small.is_alive()
        finally:
            small.stop()
    finally:
        paged.stop()
        plain.stop()
