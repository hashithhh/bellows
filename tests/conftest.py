"""Shared fixtures (tests/contract/, tests/b1/): a tiny Qwen3 checkpoint in the pinned file format.

torch and transformers are imported inside the fixtures, so collection never fails when they are
absent; the tests that need them skip instead (CI stays green before R1 lands).
"""

import json

import pytest
from support import SEED, TINY_CONFIG, TOL, write_checkpoint


@pytest.fixture(scope="session")
def tiny_state_dict():
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    arch = {k: v for k, v in TINY_CONFIG.items() if k not in ("architectures", "torch_dtype")}
    torch.manual_seed(SEED)
    model = tf.Qwen3ForCausalLM(tf.Qwen3Config(**arch))
    sd = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    # transformers initialises every norm weight to 1. With weights of 1, a norm whose weight is
    # never applied looks correct, so randomise them around 1.
    g = torch.Generator().manual_seed(SEED + 1)
    for k in sd:
        if k.endswith("norm.weight"):
            sd[k] = 1 + 0.1 * torch.randn(sd[k].shape, generator=g)
    # The real file stores lm_head.weight; keep that layout.
    sd["lm_head.weight"] = sd["model.embed_tokens.weight"].clone()
    return sd


@pytest.fixture(scope="session")
def tiny_checkpoint(tiny_state_dict, tmp_path_factory):
    return write_checkpoint(tmp_path_factory.mktemp("tiny-qwen3"), tiny_state_dict)


@pytest.fixture
def make_checkpoint(tiny_state_dict, tmp_path):
    """Write a variant: edit(state_dict_copy, config_copy) mutates both before writing."""
    counter = iter(range(1000))

    def make(edit):
        sd = dict(tiny_state_dict)
        cfg = json.loads(json.dumps(TINY_CONFIG))
        edit(sd, cfg)
        return write_checkpoint(tmp_path / f"variant{next(counter)}", sd, cfg)

    return make


@pytest.fixture(scope="session")
def oracle():
    """transformers in fp32, eager attention, no cache, called through forward (never generate)."""
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    loaded = {}

    def logits(path, ids):
        """All-position fp32 logits [T, V] for one sequence of token ids."""
        key = str(path)
        if key not in loaded:
            loaded[key] = tf.Qwen3ForCausalLM.from_pretrained(
                key, dtype=torch.float32, attn_implementation="eager"
            ).eval()
        with torch.no_grad():
            out = loaded[key](input_ids=torch.tensor([list(ids)]), use_cache=False)
        return out.logits[0].float()

    return logits


@pytest.fixture(scope="session")
def tiny_prompts():
    """Token-id prompts whose lengths sit on block-size-16 edges (ADR-011) plus a 1-token prompt."""
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(SEED + 2)
    return [torch.randint(0, 500, (n,), generator=g).tolist() for n in (1, 15, 16, 17, 20, 33)]


# Token-level tests (engine, server, B1) need a model whose greedy output depends on attention and
# positions. At HF's init scale the tiny model mostly copies its last input token: measured
# 2026-12-05, 5 of 6 prompts give one repeated token, and a cached-path position bug changes the
# tokens on 1 of 6. With the projection weights scaled by 8, every prompt gives 9-25 distinct
# tokens and the same bug changes all 6. The scaling brings near-ties, so prompts are searched.
LIVELY_SCALE = 8
LIVELY_STEPS = 32
LIVELY_LENGTHS = (1, 15, 16, 17, 31, 32, 33)  # block-size-16 edges (ADR-011)
_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@pytest.fixture(scope="session")
def lively_checkpoint(tiny_state_dict, tmp_path_factory):
    sd = {
        k: v * LIVELY_SCALE if any(p in k for p in _PROJECTIONS) else v
        for k, v in tiny_state_dict.items()
    }
    return write_checkpoint(tmp_path_factory.mktemp("lively-qwen3"), sd)


@pytest.fixture(scope="session")
def lively_cases(lively_checkpoint, oracle):
    """[(prompt_ids, oracle_greedy_tokens)], one per LIVELY_LENGTHS, LIVELY_STEPS tokens each.

    Each prompt is the first seeded draw whose every greedy step has an oracle top-1/top-2 margin
    of at least 100x the tolerance and that yields at least 4 distinct tokens. Agreement at a
    near-tie would be luck, not evidence. A greedy run's first n tokens are its n-step run.
    """
    torch = pytest.importorskip("torch")
    cases = []
    for n in LIVELY_LENGTHS:
        g = torch.Generator().manual_seed(SEED + 1000 + n)
        for _ in range(40):
            prompt = torch.randint(0, 500, (n,), generator=g).tolist()
            cur, out, margin = list(prompt), [], float("inf")
            for _ in range(LIVELY_STEPS):
                last = oracle(lively_checkpoint, cur)[-1]
                top2 = last.topk(2).values
                margin = min(margin, (top2[0] - top2[1]).item())
                out.append(int(last.argmax()))
                cur.append(out[-1])
            if margin >= 100 * TOL["atol"] and len(set(out)) >= 4:
                cases.append((prompt, out))
                break
        else:
            pytest.fail(f"no margin-safe lively prompt of length {n} in 40 draws")
    return cases


# Phase 5 (bench/prereg/B10.md): a tiny Crucible, built by Crucible's own training code
# (tests/oracle/crucible_model.py) and converted by scripts/convert_crucible.py, with a tiny BPE
# trained by the vendored Crucible tokenizer.
CRUCIBLE_TINY = {"vocab_size": 301, "d_model": 64, "n_layers": 2, "n_heads": 4, "context": 128,
                 "d_ff": 256, "rope_theta": 10_000.0, "norm_eps": 1e-6, "init_std": 0.02,
                 "tie_embeddings": True}
CRUCIBLE_TEXT = ("Once upon a time, there was a little girl named Lily. She loved to play "
                 "outside in the sun. One day, she saw a big red ball. \"Can I play?\" she "
                 "asked. Her mom said yes, and Lily was very happy.\n") * 4
# As for the lively Qwen fixture: at init scale the model mostly repeats one token, so the
# weights are scaled until greedy output depends on attention and position.
CRUCIBLE_SCALE = 6


@pytest.fixture(scope="session")
def crucible_oracle():
    """Crucible's own Transformer class (the training code), fp32."""
    pytest.importorskip("torch")
    from oracle import crucible_model

    return crucible_model


@pytest.fixture(scope="session")
def tiny_crucible_tokenizer(tmp_path_factory):
    from bellows.model.crucible_bpe import Tokenizer

    t = Tokenizer()
    t.train(CRUCIBLE_TEXT, CRUCIBLE_TINY["vocab_size"] - 1)
    t.register_special_tokens({"<|endoftext|>": CRUCIBLE_TINY["vocab_size"] - 1})
    prefix = tmp_path_factory.mktemp("crucible-bpe") / "tiny"
    t.save(str(prefix))
    return prefix.with_suffix(".model")


@pytest.fixture(scope="session")
def tiny_crucible(crucible_oracle, tiny_crucible_tokenizer, tmp_path_factory):
    """(model directory, oracle Transformer) for one seeded tiny Crucible."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from scripts.convert_crucible import convert

    torch.manual_seed(SEED)
    oracle = crucible_model_build(crucible_oracle, torch)
    out = tmp_path_factory.mktemp("tiny-crucible") / "model"
    convert(oracle.state_dict(), CRUCIBLE_TINY, tiny_crucible_tokenizer, out)
    return out, oracle


def crucible_model_build(crucible_oracle, torch):
    model = crucible_oracle.Transformer(crucible_oracle.ModelConfig(**CRUCIBLE_TINY))
    g = torch.Generator().manual_seed(SEED + 7)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=g))
            elif "proj" in name:
                p.mul_(CRUCIBLE_SCALE)
    return model.eval()
