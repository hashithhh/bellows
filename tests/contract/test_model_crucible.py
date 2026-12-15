"""Contract tests for the Crucible adapter (bench/prereg/B10.md §2), on CPU in fp32, against
Crucible's own training code as the oracle (tests/oracle/crucible_model.py)."""

import json

import pytest
from support import TOL, require_module

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
crucible = require_module("bellows.model.crucible")
from bellows.kv.allocator import KVPool  # noqa: E402
from bellows.kv.block_table import PagedKVCache  # noqa: E402
from bellows import reference  # noqa: E402

PROMPTS = [[5], [3, 9, 27, 81, 4], list(range(40, 57)), list(range(100, 298, 6))]  # 1/5/17/33


@pytest.fixture(scope="module")
def model(tiny_crucible):
    return crucible.load(tiny_crucible[0], dtype=torch.float32)


def oracle_logits(oracle, ids):
    with torch.no_grad():
        return oracle(torch.tensor([ids]))[0]


def test_full_logits_match_crucible(model, tiny_crucible):
    for ids in PROMPTS:
        got = model(torch.tensor(ids), all_logits=True)
        torch.testing.assert_close(got, oracle_logits(tiny_crucible[1], ids), **TOL)


def test_cached_greedy_matches_crucible_argmax(model, tiny_crucible):
    oracle = tiny_crucible[1]
    for ids in PROMPTS:
        cache = model.new_cache(128)
        logits, out = model(torch.tensor(ids), cache), []
        for _ in range(24):
            out.append(int(logits[-1].argmax()))
            logits = model(torch.tensor(out[-1:]), cache)
        full = oracle_logits(oracle, ids + out)
        assert [int(full[len(ids) - 1 + i].argmax()) for i in range(len(out))] == out


def test_greedy_output_depends_on_the_prompt(model):
    # The fixture is only evidence if greedy decoding is not one repeated token.
    outs = [reference.greedy(model, ids, 16) for ids in PROMPTS]
    assert all(len(set(o)) >= 3 for o in outs), outs


def test_packed_batch_matches_each_sequence(model):
    pool = KVPool(model.config, 64, block_size=4, dtype=torch.float32, device="cpu")
    caches = [PagedKVCache(pool, 64) for _ in PROMPTS]
    got = model.forward_batch([(torch.tensor(ids), c) for ids, c in zip(PROMPTS, caches)])
    for row, ids in zip(got, PROMPTS):
        torch.testing.assert_close(row, model(torch.tensor(ids))[-1], **TOL)
    for c in caches:
        c.release()


def test_paged_cache_matches_contiguous(model):
    ids = list(range(10, 47))
    pool = KVPool(model.config, 32, block_size=4, dtype=torch.float32, device="cpu")
    paged, flat = PagedKVCache(pool, 64), model.new_cache(128)
    a, b = model(torch.tensor(ids), paged), model(torch.tensor(ids), flat)
    for _ in range(8):
        token = int(a[-1].argmax())
        assert token == int(b[-1].argmax())
        a, b = model(torch.tensor([token]), paged), model(torch.tensor([token]), flat)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    paged.release()


def test_conversion_is_lossless_and_ties_the_head(model, tiny_crucible):
    for name, tensor in tiny_crucible[1].state_dict().items():
        mine = {"embedding.weight": model.embed_tokens, "lm_head.weight": model.lm_head,
                "final_norm.weight": model.norm.weight}.get(name)
        if mine is not None:
            assert torch.equal(mine, tensor), name
    assert model.lm_head is model.embed_tokens
    source = json.loads((tiny_crucible[0] / "SOURCE.json").read_text())
    assert set(source) >= {"model.safetensors", "tokenizer.model"}


def _variant(tmp_path, directory, edit):
    import shutil

    out = tmp_path / "variant"
    shutil.copytree(directory, out)
    config = json.loads((out / "config.json").read_text())
    edit(config)
    (out / "config.json").write_text(json.dumps(config))
    return out


@pytest.mark.parametrize("edit, message", [
    (lambda c: c.update(n_experts=4), "MoE"),
    (lambda c: c.update(window=128), "sliding"),
    (lambda c: c.update(tie_embeddings=False), "untied"),
    (lambda c: c.pop("architecture"), "not a converted Crucible"),
])
def test_refuses_what_it_does_not_run(tmp_path, tiny_crucible, edit, message):
    with pytest.raises(ValueError, match=message):
        crucible.load(_variant(tmp_path, tiny_crucible[0], edit))


def test_refuses_an_untied_head_in_conversion(tmp_path, tiny_crucible, tiny_crucible_tokenizer):
    from scripts.convert_crucible import convert

    sd = dict(tiny_crucible[1].state_dict())
    sd["lm_head.weight"] = sd["lm_head.weight"] + 1
    with pytest.raises(ValueError, match="not a tied"):
        convert(sd, json.loads((tiny_crucible[0] / "config.json").read_text()),
                tiny_crucible_tokenizer, tmp_path / "out")


def test_codec_round_trips_and_names_eos(tiny_crucible):
    codec = crucible.Codec(tiny_crucible[0])
    text = "Lily saw a big red ball."
    assert codec.decode(codec.encode(text)) == text
    assert codec.eos_id == json.loads((tiny_crucible[0] / "config.json").read_text())[
        "eos_token_id"]
    assert codec.decode([codec.eos_id]) == crucible.EOS_TEXT
    # Special-token text in a prompt is ordinary text, never the EOS id (server.md: no special
    # tokens added to a prompt).
    assert codec.eos_id not in codec.encode("The end.<|endoftext|>")
