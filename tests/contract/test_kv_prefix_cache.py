"""Contract tests for kv/prefix_cache.py and its use by the cache and engine
(docs/specs/kv-prefix-cache.md)."""

import random

import pytest
from support import TOL, require_module

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")
qwen3 = require_module("bellows.model.qwen3")
engine_mod = require_module("bellows.engine")
from bellows.kv.allocator import BlockAllocator, KVPool, OutOfBlocks  # noqa: E402
from bellows.kv.block_table import PagedKVCache  # noqa: E402
from bellows.kv.prefix_cache import PrefixCache  # noqa: E402

BS = 4


def ids(xs):
    return torch.tensor(xs, dtype=torch.long)


def filled(pc, tokens):
    """A request that held `tokens`: allocate its blocks, register, release. Returns its blocks."""
    blocks = pc.allocate(-(-len(tokens) // BS))
    pc.register(blocks, tokens)
    pc.release(blocks)
    return blocks


def test_c1_match_full_blocks_only():
    pc = PrefixCache(BlockAllocator(16), BS)
    a = list(range(10, 23))  # 13 tokens: 3 full blocks + 1 token
    blocks = filled(pc, a)
    assert pc.num_cached == 3 and pc.num_evictable == 3
    assert pc.match(a) == blocks[:3]  # ids[:-1] has 12 tokens = 3 full blocks
    pc.release(blocks[:3])
    assert pc.match(a[:12]) == blocks[:2]  # the last token must be recomputed
    pc.release(blocks[:2])
    assert pc.match(a[:5] + [99] * 8) == blocks[:1]
    pc.release(blocks[:1])
    assert pc.match([1, 2, 3]) == []
    assert pc.match(a[:4]) == []  # 4 tokens: ids[:-1] has no full block


def test_c2_parent_matters():
    pc = PrefixCache(BlockAllocator(16), BS)
    filled(pc, [1, 2, 3, 4, 5, 6, 7, 8, 9])
    # Second block's tokens equal, first block's differ: no match at all.
    assert pc.match([0, 2, 3, 4, 5, 6, 7, 8, 9]) == []
    # The cached second block's tokens, now at the start: same tokens, different position and
    # context, so its KV is not reusable.
    assert pc.match([5, 6, 7, 8, 9]) == []


def test_c3_refcounts():
    alloc = BlockAllocator(6)
    pc = PrefixCache(alloc, BS)
    a = list(range(9))
    blocks = filled(pc, a)
    x = pc.match(a)  # one user
    y = pc.match(a)  # two users of the same blocks
    assert x == y == blocks[:2] and pc.num_evictable == 0
    with pytest.raises(OutOfBlocks):
        pc.allocate(alloc.num_free + 1)  # referenced blocks cannot be evicted
    pc.release(x)
    assert pc.num_evictable == 0  # still used by y
    pc.release(y)
    assert pc.num_evictable == 2
    with pytest.raises(ValueError):
        pc.release(y)  # one release too many


def test_c4_lru_eviction():
    alloc = BlockAllocator(4)
    pc = PrefixCache(alloc, BS)
    old = filled(pc, [1] * 5)  # cached block 0 holds [1,1,1,1]
    new = filled(pc, [2] * 5)
    assert alloc.num_free == 2 and pc.num_evictable == 2
    pc.release(pc.match([1] * 5))  # touch "old": now "new" is least recently used
    got = pc.allocate(3)
    assert new[0] in got and old[0] not in got and pc.evictions == 1
    assert pc.match([2] * 5) == [] and pc.match([1] * 5) == old[:1]
    pc.release(old[:1])
    before = (alloc.num_free, pc.num_cached, pc.num_evictable, pc.evictions)
    with pytest.raises(OutOfBlocks):
        pc.allocate(2)  # 0 free + 1 evictable
    assert (alloc.num_free, pc.num_cached, pc.num_evictable, pc.evictions) == before


def test_c5_clear():
    alloc = BlockAllocator(8)
    pc = PrefixCache(alloc, BS)
    filled(pc, list(range(9)))
    held = pc.match(list(range(20, 29))) or None  # nothing cached there
    assert held is None
    x = filled(pc, list(range(30, 39)))
    kept = pc.match(list(range(30, 39)))
    pc.clear()
    assert pc.num_cached == 2 and pc.num_evictable == 0  # the referenced ones stay
    pc.release(kept)
    pc.clear()
    assert pc.num_cached == 0 and alloc.num_free == 8 and x


@pytest.fixture(scope="module")
def model(tiny_checkpoint):
    return qwen3.load(tiny_checkpoint, dtype=torch.float32, device="cpu")


def run_request(model, pool, pc, tokens):
    cache = PagedKVCache(pool, len(tokens), prefix=pc)
    reused = pc.match(tokens)
    cache.adopt(reused)
    logits = model(ids(tokens[len(cache):]), cache, all_logits=True)
    pc.register(cache.block_ids, tokens[:len(cache)])
    blocks = list(cache.block_ids)
    cache.release()
    return logits, reused, blocks


def test_c6_warm_equals_cold(model):
    g = torch.Generator().manual_seed(3)
    shared = torch.randint(0, 500, (13,), generator=g).tolist()
    a = shared + torch.randint(0, 500, (6,), generator=g).tolist()
    b = shared + torch.randint(0, 500, (9,), generator=g).tolist()
    pool = KVPool(model.config, 32, block_size=BS, dtype=model.dtype, device="cpu")
    pc = PrefixCache(pool.allocator, BS)
    run_request(model, pool, pc, a)
    reused_ids = pc.match(b)
    pc.release(reused_ids)
    snap = pool.k[:, reused_ids].clone(), pool.v[:, reused_ids].clone()
    warm, reused, _ = run_request(model, pool, pc, b)
    assert reused == reused_ids and len(reused) == 3  # 12 shared tokens = 3 full blocks
    assert torch.equal(pool.k[:, reused], snap[0]) and torch.equal(pool.v[:, reused], snap[1])
    cold = model(ids(b), all_logits=True)[12:]
    torch.testing.assert_close(warm, cold, **TOL)


def drain(request, timeout=30):
    tokens = []
    while True:
        event = request.events.get(timeout=timeout)
        if isinstance(event, engine_mod.Done):
            return tokens, event
        tokens.append(event.token_id)


def test_c7_engine_prefix(lively_checkpoint, lively_cases):
    lively = qwen3.load(lively_checkpoint, dtype=torch.float32)
    pool = KVPool(lively.config, 64, block_size=BS, dtype=lively.dtype, device="cpu")
    eng = engine_mod.Engine(lively, max_len=128, eos_ids=(), kv_pool=pool, prefix_cache=True)
    eng.start()
    try:
        for prompt, expected in lively_cases:
            for warm in (False, True):
                before = eng.stats["prefix_hit_blocks"]
                got, done = drain(eng.submit(prompt, len(expected), ignore_eos=True))
                assert done.reason == "length", (warm, len(prompt), done)
                assert got == expected, (warm, len(prompt), eng.stats)
                hits = eng.stats["prefix_hit_blocks"] - before
                if warm:
                    assert hits == (len(prompt) - 1) // BS
                assert eng.stats["prefix_hits_per_request"][-1] == hits
        eng.clear_prefix_cache()
        assert pool.allocator.num_free == 64
        before = eng.stats["prefix_hit_blocks"]
        prompt, expected = lively_cases[-1]
        got, _ = drain(eng.submit(prompt, len(expected), ignore_eos=True))
        assert got == expected and eng.stats["prefix_hit_blocks"] == before
    finally:
        eng.stop()
    off = engine_mod.Engine(lively, max_len=128, eos_ids=(), kv_pool=pool)
    off.start()
    try:
        prompt, expected = lively_cases[-1]
        for _ in range(2):
            got, _ = drain(off.submit(prompt, len(expected), ignore_eos=True))
            assert got == expected
        assert off.stats["prefix_hit_blocks"] == 0
    finally:
        off.stop()


def test_c9_engine_under_eviction(lively_checkpoint, lively_cases):
    """2.3 through the engine: a pool too small to keep every prompt's blocks. Older cached
    blocks are evicted, outputs stay the oracle's, a warm request still reuses its own blocks
    (matched blocks are referenced, so never evictable), and nothing leaks."""
    lively = qwen3.load(lively_checkpoint, dtype=torch.float32)
    pool = KVPool(lively.config, 20, block_size=BS, dtype=lively.dtype, device="cpu")
    eng = engine_mod.Engine(lively, max_len=128, eos_ids=(), kv_pool=pool, prefix_cache=True)
    eng.start()
    try:
        for prompt, expected in lively_cases:
            for warm in (False, True):
                got, done = drain(eng.submit(prompt, len(expected), ignore_eos=True))
                assert got == expected and done.reason == "length", (warm, len(prompt))
                if warm:
                    assert eng.stats["prefix_hits_per_request"][-1] == (len(prompt) - 1) // BS
        per_request = eng.stats["prefix_evictions_per_request"]
        assert len(per_request) == 2 * len(lively_cases)
        assert sum(per_request) == eng.prefix.evictions > 0
        assert pool.allocator.num_free + eng.prefix.num_evictable == 20
    finally:
        eng.stop()

def test_c8_random_accounting():
    rng = random.Random(1)
    alloc = BlockAllocator(20)
    pc = PrefixCache(alloc, BS)
    live: list[list[int]] = []
    for _ in range(3000):
        r = rng.random()
        if r < 0.4:
            toks = [rng.randint(0, 2) for _ in range(rng.randint(1, 14))]
            reused = pc.match(toks)
            try:
                extra = pc.allocate(-(-len(toks) // BS) - len(reused))
            except OutOfBlocks:
                pc.release(reused)
                continue
            blocks = reused + extra
            pc.register(blocks, toks)
            live.append(blocks)
        elif r < 0.8 and live:
            pc.release(live.pop(rng.randrange(len(live))))
        elif r < 0.85:
            pc.clear()
        held = {b for blocks in live for b in blocks}
        assert alloc.num_free + pc.num_cached + len(held - pc.cached_blocks()) == 20
        assert not held & pc.evictable_blocks()
    for blocks in live:
        pc.release(blocks)
    pc.clear()
    assert alloc.num_free == 20
