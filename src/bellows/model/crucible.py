"""Crucible S25 served by Bellows: its weights through the Qwen3 forward's packed attention,
paging and batching (bench/prereg/B10.md §2).

Crucible's block is Qwen3's with three things missing or simpler: no QK-norm, a GELU MLP with
no gate, and as many K/V heads as query heads. Everything that touches the KV cache or the batch
(`Qwen3._hidden`, `forward`, `forward_batch`, `Attention.forward/_attend`) is inherited, not
copied, so a fix there reaches both models and B1 judges one code path. The independent oracle
is Crucible's own training code (tests/oracle/crucible_model.py).

The model directory is written by scripts/convert_crucible.py: config.json (Crucible's
`model_config` plus `"architecture": "crucible"`), model.safetensors (Crucible's tensor names)
and tokenizer.model (Crucible's BPE, read by the vendored `crucible_bpe`).
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from bellows.model import qwen3

EOS_TEXT = "<|endoftext|>"


def read_config(path: Path) -> qwen3.Qwen3Config:
    raw = json.loads((path / "config.json").read_text())
    if raw.get("architecture") != "crucible":
        raise ValueError(f"{path} is not a converted Crucible model")
    # The Phase 4 ablations (ADR-0009) change the arithmetic; this adapter does not run them.
    if raw.get("n_experts", 1) != 1:
        raise ValueError(f"n_experts={raw['n_experts']} (MoE) is not supported")
    if raw.get("window", 0) != 0:
        raise ValueError(f"window={raw['window']} (sliding attention) is not supported")
    if not raw.get("tie_embeddings", False):
        raise ValueError("untied embeddings are not supported")
    d, heads = raw["d_model"], raw["n_heads"]
    if d % heads:
        raise ValueError(f"d_model {d} is not divisible by n_heads {heads}")
    return qwen3.Qwen3Config(
        vocab_size=raw["vocab_size"], hidden_size=d, intermediate_size=raw["d_ff"],
        num_hidden_layers=raw["n_layers"], num_attention_heads=heads,
        num_key_value_heads=heads,          # plain multi-head attention: one K/V head per query head
        head_dim=d // heads, rms_norm_eps=raw["norm_eps"], rope_theta=raw["rope_theta"],
        max_position_embeddings=raw["context"], tie_word_embeddings=True)


def expected_shapes(c: qwen3.Qwen3Config) -> dict[str, tuple[int, ...]]:
    d, ff = c.hidden_size, c.intermediate_size
    shapes = {"embedding.weight": (c.vocab_size, d), "final_norm.weight": (d,)}
    for i in range(c.num_hidden_layers):
        p = f"blocks.{i}."
        shapes |= {
            p + "attn_norm.weight": (d,), p + "mlp_norm.weight": (d,),
            p + "attn.q_proj.weight": (d, d), p + "attn.k_proj.weight": (d, d),
            p + "attn.v_proj.weight": (d, d), p + "attn.o_proj.weight": (d, d),
            p + "mlp.up_proj.weight": (ff, d), p + "mlp.down_proj.weight": (d, ff),
        }
    return shapes


def read_weights(path: Path, c: qwen3.Qwen3Config, dtype, device) -> dict[str, torch.Tensor]:
    expected = expected_shapes(c)
    with safe_open(str(path / "model.safetensors"), framework="pt") as f:
        names = set(f.keys())
        # The tied head is the embedding; a separate lm_head tensor would be ignored, so refuse it.
        for name in sorted(names - expected.keys()):
            raise ValueError(f"unexpected tensor {name}")
        for name in sorted(expected.keys() - names):
            raise ValueError(f"missing tensor {name}")
        for name in sorted(names):
            got = tuple(f.get_slice(name).get_shape())
            if got != expected[name]:
                raise ValueError(f"tensor {name} has shape {list(got)}, expected "
                                 f"{list(expected[name])}")
        return {name: f.get_tensor(name).to(device=device, dtype=dtype) for name in sorted(names)}


class Attention(qwen3.Attention):
    """Qwen3's attention with the QK-norm left out. forward and _attend are inherited."""

    def __init__(self, w: dict[str, torch.Tensor], c: qwen3.Qwen3Config):
        # Not qwen3.Attention.__init__: it builds the QK-norm from weights Crucible does not have.
        torch.nn.Module.__init__(self)
        param = lambda t: torch.nn.Parameter(t, requires_grad=False)  # noqa: E731
        self.q_proj, self.k_proj = param(w["q_proj.weight"]), param(w["k_proj.weight"])
        self.v_proj, self.o_proj = param(w["v_proj.weight"]), param(w["o_proj.weight"])
        self.q_norm = self.k_norm = torch.nn.Identity()
        self.heads, self.kv_heads, self.head_dim = (
            c.num_attention_heads, c.num_key_value_heads, c.head_dim)


class Layer(torch.nn.Module):
    """Pre-norm block: x + attn(norm(x)), then x + down(gelu(up(norm(x)))), as Crucible's Block."""

    def __init__(self, w: dict[str, torch.Tensor], c: qwen3.Qwen3Config):
        super().__init__()
        self.input_layernorm = qwen3.RMSNorm(w["attn_norm.weight"], c.rms_norm_eps)
        self.post_attention_layernorm = qwen3.RMSNorm(w["mlp_norm.weight"], c.rms_norm_eps)
        self.self_attn = Attention({k[5:]: v for k, v in w.items() if k.startswith("attn.")}, c)
        self.up_proj = torch.nn.Parameter(w["mlp.up_proj.weight"], requires_grad=False)
        self.down_proj = torch.nn.Parameter(w["mlp.down_proj.weight"], requires_grad=False)

    def forward(self, x, cos, sin, segments):
        a, new_kv = self.self_attn(self.input_layernorm(x), cos, sin, segments)
        x = x + a
        # Exact GELU (erf), F.gelu's default and what Crucible trained with.
        h = F.gelu(F.linear(self.post_attention_layernorm(x), self.up_proj))
        return x + F.linear(h, self.down_proj), new_kv


class Crucible(qwen3.Qwen3):
    """Same interface as Qwen3 (`forward`, `forward_batch`, `new_cache`, `config`), so the
    engines, the KV pool and bellows.reference take it unchanged."""

    def __init__(self, config: qwen3.Qwen3Config, weights: dict[str, torch.Tensor]):
        # Not qwen3.Qwen3.__init__: the tensor names differ. The attributes it sets are the ones
        # the inherited methods read: config, embed_tokens, layers, norm, lm_head, inv_freq.
        torch.nn.Module.__init__(self)
        self.config = config
        self.embed_tokens = torch.nn.Parameter(weights["embedding.weight"], requires_grad=False)
        self.layers = torch.nn.ModuleList(
            Layer({k[len(p):]: v for k, v in weights.items() if k.startswith(p)}, config)
            for p in (f"blocks.{i}." for i in range(config.num_hidden_layers)))
        self.norm = qwen3.RMSNorm(weights["final_norm.weight"], config.rms_norm_eps)
        self.lm_head = self.embed_tokens            # tied (Crucible ADR-0006)
        d = config.head_dim
        # theta ** (-i / half) in Crucible; 1 / theta ** (2i / d) here: the same angles, and the
        # premise check (B10.md §2) put the logit difference at 5.7e-6 in fp32.
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, d, 2, dtype=torch.float) / d))
        self.register_buffer("inv_freq", inv_freq.to(self.embed_tokens.device), persistent=False)


def load(path: str | os.PathLike, *, dtype: torch.dtype = torch.float32,
         device: str | torch.device = "cpu") -> Crucible:
    if dtype not in qwen3.DTYPES:
        raise ValueError(f"dtype must be torch.float32 or torch.bfloat16, got {dtype}")
    path = Path(path)
    config = read_config(path)
    return Crucible(config, read_weights(path, config, dtype, torch.device(device))).eval()


class Codec:
    """server.TextCodec for Crucible's BPE: raw text in (special-token text is ordinary text, as
    the Qwen codec adds and allows no special tokens), every id decoded, EOS included."""

    def __init__(self, model_dir: str | os.PathLike):
        from bellows.model.crucible_bpe import Tokenizer

        self.tokenizer = Tokenizer()
        # Tokenizer.load takes the path without its ".model" suffix.
        self.tokenizer.load(str(Path(model_dir) / "tokenizer"))
        self.eos_id = self.tokenizer.special_tokens[EOS_TEXT]

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids))
