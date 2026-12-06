"""Contract tests for src/bellows/model/qwen3.py (spec: docs/specs/model-qwen3.md).

They skip until the module exists, then hold it to the spec: every test names the invariant (M*)
or failure mode (F*) it checks.
"""

import pytest
from support import TINY_CONFIG, TOL, require_module

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")
qwen3 = require_module("bellows.model.qwen3")

V = TINY_CONFIG["vocab_size"]
# bf16 drift allowed in M7. transformers' own bf16 vs fp32 logits differ by at most 0.0065 on this
# fixture (measured 2026-12-05); 0.05 leaves room for a different op order, not for a wrong formula.
BF16_ATOL = 0.05


def ids(xs):
    return torch.tensor(xs, dtype=torch.long)


@pytest.fixture(scope="module")
def model(tiny_checkpoint):
    return qwen3.load(tiny_checkpoint, dtype=torch.float32, device="cpu")


@pytest.fixture(scope="module")
def sequence():
    """A 40-token sequence: crosses the 16 and 32 block edges in later phases."""
    g = torch.Generator().manual_seed(7)
    return torch.randint(0, 500, (40,), generator=g).tolist()


def test_m1_matches_oracle_without_cache(model, tiny_checkpoint, oracle, tiny_prompts):
    for p in tiny_prompts:
        got = model(ids(p), all_logits=True)
        assert got.shape == (len(p), V)
        torch.testing.assert_close(got.float(), oracle(tiny_checkpoint, p), **TOL)


@pytest.mark.parametrize(
    "chunks",
    [[40], [20] + [1] * 20, [7, 13] + [1] * 20, [1] * 40],
    ids=["one-shot", "prefill20-then-decode", "two-chunk-prefill", "all-decode"],
)
def test_m2_cache_chunkings_match_no_cache(model, sequence, chunks):
    expected = model(ids(sequence), all_logits=True)
    cache = model.new_cache(max_len=40)  # filling the cache exactly to max_len must work
    got, start = [], 0
    for n in chunks:
        got.append(model(ids(sequence[start : start + n]), cache, all_logits=True))
        start += n
        assert len(cache) == start
    torch.testing.assert_close(torch.cat(got), expected, **TOL)


def test_m2_decode_last_position_with_cache(model, sequence):
    # The engine's actual path: prefill, then one token at a time, last-position logits only.
    expected = model(ids(sequence), all_logits=True)
    cache = model.new_cache(max_len=64)
    rows = [model(ids(sequence[:16]), cache)]
    for t in sequence[16:]:
        rows.append(model(ids([t]), cache))
    torch.testing.assert_close(torch.cat(rows), expected[15:], **TOL)


def test_m3_default_is_last_position(model, sequence):
    last = model(ids(sequence))
    assert last.shape == (1, V)
    assert torch.equal(last, model(ids(sequence), all_logits=True)[-1:])


def test_m4_head_without_lm_head(make_checkpoint, oracle, tiny_prompts):
    path = make_checkpoint(lambda sd, cfg: sd.pop("lm_head.weight"))
    m = qwen3.load(path, dtype=torch.float32)
    for p in tiny_prompts:
        torch.testing.assert_close(m(ids(p), all_logits=True), oracle(path, p), **TOL)


def test_m4_head_stored_differs(make_checkpoint, oracle, tiny_prompts):
    # transformers 5.26.0 keeps a stored lm_head.weight that differs from the embeddings, despite
    # tie_word_embeddings=true (checked 2026-12-05). Bellows must agree with its oracle.
    def edit(sd, cfg):
        g = torch.Generator().manual_seed(11)
        sd["lm_head.weight"] = 0.02 * torch.randn(sd["lm_head.weight"].shape, generator=g)

    path = make_checkpoint(edit)
    m = qwen3.load(path, dtype=torch.float32)
    for p in tiny_prompts:
        torch.testing.assert_close(m(ids(p), all_logits=True), oracle(path, p), **TOL)


def test_m5_deterministic_and_stateless(model, sequence):
    first = model(ids(sequence), all_logits=True)
    cache = model.new_cache(max_len=64)
    model(ids(sequence[:10]), cache)  # using a cache must not affect later no-cache calls
    second = model(ids(sequence), all_logits=True)
    assert torch.equal(first, second)


def test_m6_no_grad(model, sequence):
    assert not model(ids(sequence)).requires_grad
    cache = model.new_cache(max_len=64)
    assert not model(ids(sequence), cache).requires_grad


def test_m7_bf16_load(tiny_checkpoint, model, sequence):
    m16 = qwen3.load(tiny_checkpoint, dtype=torch.bfloat16)
    floats = [t for t in m16.state_dict().values() if t.is_floating_point()]
    assert floats, "weights must be registered as parameters or buffers"
    assert all(t.dtype == torch.bfloat16 for t in floats)
    got = m16(ids(sequence), all_logits=True)
    assert got.dtype == torch.bfloat16
    want = model(ids(sequence), all_logits=True)
    torch.testing.assert_close(got.float(), want, rtol=0, atol=BF16_ATOL)


def test_m7_fp32_load_is_fp32(model):
    floats = [t for t in model.state_dict().values() if t.is_floating_point()]
    assert floats and all(t.dtype == torch.float32 for t in floats)


def test_f1_cache_overflow(model):
    cache = model.new_cache(max_len=8)
    model(ids([1, 2, 3, 4, 5]), cache)
    with pytest.raises(ValueError):
        model(ids([6, 7, 8, 9]), cache)
    assert len(cache) == 5
    model(ids([6, 7, 8]), cache)
    assert len(cache) == 8


@pytest.mark.parametrize(
    "bad",
    [
        lambda: torch.tensor([[1, 2, 3]]),
        lambda: torch.tensor([], dtype=torch.long),
        lambda: torch.tensor([1.0, 2.0]),
        lambda: torch.tensor([1, V]),
        lambda: torch.tensor([-1, 2]),
    ],
    ids=["2-D", "empty", "float", "id==vocab", "negative"],
)
def test_f2_bad_input_ids(model, bad):
    with pytest.raises(ValueError):
        model(bad())
    cache = model.new_cache(max_len=16)
    model(ids([1, 2]), cache)
    with pytest.raises(ValueError):
        model(bad(), cache)
    assert len(cache) == 2


@pytest.mark.parametrize(
    "key,value",
    [
        ("rope_scaling", {"rope_type": "yarn", "factor": 4.0}),
        ("use_sliding_window", True),
        ("attention_bias", True),
    ],
)
def test_f3_unsupported_config(make_checkpoint, key, value):
    def edit(sd, cfg):
        cfg[key] = value
        if key == "use_sliding_window":
            cfg["sliding_window"] = 8

    path = make_checkpoint(edit)
    with pytest.raises(ValueError, match=key):
        qwen3.load(path)


def test_f4_missing_tensor(make_checkpoint):
    name = "model.layers.1.mlp.up_proj.weight"
    path = make_checkpoint(lambda sd, cfg: sd.pop(name))
    with pytest.raises(ValueError, match=name):
        qwen3.load(path)


def test_f4_wrong_shape(make_checkpoint):
    name = "model.layers.0.self_attn.q_proj.weight"  # real shape [128, 64] here

    def edit(sd, cfg):
        sd[name] = torch.zeros(64, 64)

    path = make_checkpoint(edit)
    with pytest.raises(ValueError, match=name):
        qwen3.load(path)


def test_f4_unexpected_tensor(make_checkpoint):
    name = "model.layers.0.self_attn.q_proj.bias"

    def edit(sd, cfg):
        sd[name] = torch.zeros(128)

    path = make_checkpoint(edit)
    with pytest.raises(ValueError, match=name):
        qwen3.load(path)


def test_f5_bad_dtype(tiny_checkpoint):
    with pytest.raises(ValueError):
        qwen3.load(tiny_checkpoint, dtype=torch.float16)


def test_mb1_forward_batch_matches_each_sequence(model, tiny_prompts):
    """3.1: one packed forward over prefills and decodes gives each sequence the last-position
    logits of its own forward, and leaves each cache as its own forward would (up to rounding:
    the matmuls see different row counts). Contiguous and paged caches both."""
    from bellows.kv.allocator import KVPool
    from bellows.kv.block_table import PagedKVCache

    pool = KVPool(model.config, 64, block_size=4, dtype=torch.float32, device="cpu")
    for paged in (False, True):
        new = (lambda: PagedKVCache(pool, 80)) if paged else (lambda: model.new_cache(80))
        a, b = [new() for _ in tiny_prompts], [new() for _ in tiny_prompts]
        batch = []
        for i, p in enumerate(tiny_prompts):
            if i % 2:                       # odd: already prefilled, decodes one token now
                model(ids(p), a[i])
                model(ids(p), b[i])
                batch.append((ids([7 + i]), a[i]))
            else:                           # even: prefills in the batch
                batch.append((ids(p), a[i]))
        out = model.forward_batch(batch)
        assert out.shape == (len(tiny_prompts), model.config.vocab_size)
        for j, (x, _) in enumerate(batch):
            torch.testing.assert_close(out[j], model(x, b[j])[0], **TOL)
            assert len(a[j]) == len(b[j])
            for layer in range(model.config.num_hidden_layers):
                for got, want in zip(a[j].past(layer), b[j].past(layer)):
                    torch.testing.assert_close(got, want, **TOL)
        if paged:
            for c in a + b:
                c.release()


def test_mb2_forward_batch_refuses_bad_batches(model):
    c = model.new_cache(8)
    with pytest.raises(ValueError):
        model.forward_batch([])
    with pytest.raises(ValueError):
        model.forward_batch([(ids([1]), c), (ids([2]), c)])
    with pytest.raises(ValueError):
        model.forward_batch([(ids([1]), None)])
