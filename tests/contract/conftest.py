"""Fixtures for the contract tests: a tiny Qwen3 checkpoint in the pinned file format.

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


@pytest.fixture(scope="session")
def oracle_tokens(tiny_checkpoint, oracle):
    """oracle_tokens(prompt, n): the oracle's greedy tokens on the tiny checkpoint.

    Refuses (errors) when a step's top-1/top-2 margin is within 100x the tolerance: agreement
    with the oracle at such a step would be luck, not evidence.
    """
    done = {}

    def tokens(prompt, n):
        key = (tuple(prompt), n)
        if key not in done:
            cur, out = list(prompt), []
            for _ in range(n):
                last = oracle(tiny_checkpoint, cur)[-1]
                top2 = last.topk(2).values
                margin = (top2[0] - top2[1]).item()
                assert margin >= 100 * TOL["atol"], f"near-tie in the fixture: margin {margin:.3g}"
                out.append(int(last.argmax()))
                cur.append(out[-1])
            done[key] = out
        return list(done[key])

    return tokens
