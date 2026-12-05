"""B9 driver on CPU: one pair per arm through real engines and servers on the tiny model."""

import pytest
from support import require_module, serving

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("uvicorn")
pytest.importorskip("httpx")
qwen3 = require_module("bellows.model.qwen3")
engine_mod = require_module("bellows.engine")
server_mod = require_module("bellows.server")
from bellows.kv.allocator import KVPool  # noqa: E402
from bench import b9  # noqa: E402
from fakes import IdCodec  # noqa: E402


def test_pair_counts_hits_and_times_ttft(tiny_checkpoint, monkeypatch):
    codec = IdCodec()
    # Same shape as B9.md §2, scaled to block size 4: 8 shared tokens = 2 full blocks.
    monkeypatch.setattr(b9, "PRIMER", codec.decode([5] * 8 + [9] * 4))
    monkeypatch.setattr(b9, "MEASURED", codec.decode([5] * 12))
    monkeypatch.setattr(b9, "SHARED_BLOCKS", 2)
    monkeypatch.setattr(b9, "MEASURED_TOKENS", 3)
    monkeypatch.setattr(b9, "MEASURED_IDS", (5,) * 12)
    model = qwen3.load(tiny_checkpoint, dtype=torch.float32)
    results = {}
    for arm in ("off", "on"):
        pool = KVPool(model.config, 16, block_size=4, dtype=model.dtype, device="cpu")
        with serving(engine_mod, server_mod, model, codec, max_len=32, kv_pool=pool,
                     prefix_cache=arm == "on") as (base, engine):
            for _ in range(2):  # the second pair proves the clear between pairs
                results[arm] = b9.pair(arm, base, engine)
    assert results["on"]["hit_blocks"] == 2 and results["off"]["hit_blocks"] == 0
    assert results["on"]["tokens"] == results["off"]["tokens"]  # fp32 on CPU
    assert all(r["ttft_ms"] > 0 for r in results.values())
