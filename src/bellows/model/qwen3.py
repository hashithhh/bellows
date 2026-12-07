# 2026-12-06 (Phase 3, step 3.1): packed multi-sequence
# forward (`forward_batch`, attention split per sequence).
# 2026-12-07 (Phase 4, B6): `_role_range` names each
# sequence's own work (KV gather, attention, KV write) by role while a profiler records.
"""Qwen3 forward pass on HF safetensors weights, with a contiguous KV cache for one sequence.

Spec: docs/specs/model-qwen3.md. transformers is the test oracle only (ADR-007). The arithmetic
follows transformers 5.26.0 `modeling_qwen3.py` op for op where the order changes rounding:
RMSNorm in fp32 and cast back before the weight, RoPE angles in fp32, softmax inside SDPA.
Attention goes through `F.scaled_dot_product_attention`, so the D7 backend switch governs it.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
from dataclasses import dataclass, fields
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

DTYPES = (torch.float32, torch.bfloat16)
INTEGER_DTYPES = (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8)


@dataclass(frozen=True)
class Qwen3Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool


def read_config(path: Path) -> Qwen3Config:
    raw = json.loads((path / "config.json").read_text())
    # Each of these changes the arithmetic. Refusing is better than silently ignoring one (F3).
    if raw.get("rope_scaling") is not None:
        raise ValueError(f"rope_scaling={raw['rope_scaling']!r} is not supported")
    if raw.get("use_sliding_window"):
        raise ValueError("use_sliding_window=true is not supported")
    if raw.get("attention_bias"):
        raise ValueError("attention_bias=true is not supported")
    if raw.get("hidden_act", "silu") != "silu":
        raise ValueError(f"hidden_act={raw['hidden_act']!r} is not supported")
    try:
        return Qwen3Config(**{f.name: raw[f.name] for f in fields(Qwen3Config)})
    except KeyError as e:
        raise ValueError(f"config.json has no {e.args[0]}") from None


def expected_shapes(c: Qwen3Config) -> dict[str, tuple[int, ...]]:
    """Every tensor the checkpoint must hold, except the optional lm_head.weight."""
    q_width = c.num_attention_heads * c.head_dim  # not hidden_size: 2048 vs 1024 in the real model
    kv_width = c.num_key_value_heads * c.head_dim
    shapes = {
        "model.embed_tokens.weight": (c.vocab_size, c.hidden_size),
        "model.norm.weight": (c.hidden_size,),
    }
    for i in range(c.num_hidden_layers):
        p = f"model.layers.{i}."
        shapes |= {
            p + "input_layernorm.weight": (c.hidden_size,),
            p + "post_attention_layernorm.weight": (c.hidden_size,),
            p + "self_attn.q_proj.weight": (q_width, c.hidden_size),
            p + "self_attn.k_proj.weight": (kv_width, c.hidden_size),
            p + "self_attn.v_proj.weight": (kv_width, c.hidden_size),
            p + "self_attn.o_proj.weight": (c.hidden_size, q_width),
            p + "self_attn.q_norm.weight": (c.head_dim,),
            p + "self_attn.k_norm.weight": (c.head_dim,),
            p + "mlp.gate_proj.weight": (c.intermediate_size, c.hidden_size),
            p + "mlp.up_proj.weight": (c.intermediate_size, c.hidden_size),
            p + "mlp.down_proj.weight": (c.hidden_size, c.intermediate_size),
        }
    return shapes


def read_weights(path: Path, c: Qwen3Config, dtype, device) -> dict[str, torch.Tensor]:
    expected = expected_shapes(c)
    head = (c.vocab_size, c.hidden_size)
    with safe_open(str(path / "model.safetensors"), framework="pt") as f:
        names = set(f.keys())
        # Check every name and shape from the header before reading any data (F4).
        for name in sorted(names - expected.keys() - {"lm_head.weight"}):
            raise ValueError(f"unexpected tensor {name}")
        for name in sorted(expected.keys() - names):
            raise ValueError(f"missing tensor {name}")
        for name in sorted(names):
            want = expected.get(name, head)
            got = tuple(f.get_slice(name).get_shape())
            if got != want:
                raise ValueError(f"tensor {name} has shape {list(got)}, expected {list(want)}")
        return {name: f.get_tensor(name).to(device=device, dtype=dtype) for name in sorted(names)}


class RMSNorm(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalise in fp32, cast back, then scale: transformers' order. Scaling in fp32 first
        # rounds differently in bf16.
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(x.dtype)


class KVCache:
    """Keys and values of one sequence, per layer, stored contiguously up to max_len tokens."""

    def __init__(self, c: Qwen3Config, max_len: int, dtype, device):
        if max_len < 1:
            raise ValueError(f"max_len must be at least 1, got {max_len}")
        self.max_len = max_len
        shape = (c.num_hidden_layers, c.num_key_value_heads, max_len, c.head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.length = 0

    def __len__(self) -> int:
        return self.length

    # The cache protocol (docs/specs/kv-block-table.md), shared with the paged cache so that
    # forward() does not care which one it has.
    def reserve(self, t: int) -> None:
        if self.length + t > self.max_len:
            raise ValueError(f"cache holds {self.length} of {self.max_len} tokens; "
                             f"{t} more do not fit")

    def past(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k[layer, :, :self.length], self.v[layer, :, :self.length]

    def write(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> None:
        self.k[layer, :, self.length:self.length + k.shape[1]] = k
        self.v[layer, :, self.length:self.length + v.shape[1]] = v

    def advance(self, t: int) -> None:
        self.length += t


class Attention(torch.nn.Module):
    def __init__(self, w: dict[str, torch.Tensor], c: Qwen3Config):
        super().__init__()
        param = lambda t: torch.nn.Parameter(t, requires_grad=False)  # noqa: E731
        self.q_proj, self.k_proj = param(w["q_proj.weight"]), param(w["k_proj.weight"])
        self.v_proj, self.o_proj = param(w["v_proj.weight"]), param(w["o_proj.weight"])
        self.q_norm = RMSNorm(w["q_norm.weight"], c.rms_norm_eps)
        self.k_norm = RMSNorm(w["k_norm.weight"], c.rms_norm_eps)
        self.heads, self.kv_heads, self.head_dim = (
            c.num_attention_heads, c.num_key_value_heads, c.head_dim)

    def forward(self, x, cos, sin, segments):
        """x [T, hidden] holds one or more sequences back to back (3.1: a packed batch).
        `segments` lists (t, past_k, past_v) per sequence, in order, summing to T; past_k/past_v
        are [kv_heads, L, D] or None. Returns (out [T, hidden], [(k, v) per sequence])."""
        t_all = x.shape[0]
        # Projections, QK-norm and RoPE are per token, so they run once over every sequence's
        # tokens: this is where batching saves work. Only attention is per sequence.
        q = self.q_norm(F.linear(x, self.q_proj).view(t_all, self.heads, self.head_dim))
        k = self.k_norm(F.linear(x, self.k_proj).view(t_all, self.kv_heads, self.head_dim))
        v = F.linear(x, self.v_proj).view(t_all, self.kv_heads, self.head_dim)
        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)  # [heads, T, D]
        q, k = rope(q, cos, sin), rope(k, cos, sin)

        outs, new_kv, start = [], [], 0
        for t, past_k, past_v in segments:
            sl = slice(start, start + t)
            start += t
            with _role_range(t, past_k is not None):
                outs.append(self._attend(q[:, sl], k[:, sl], v[:, sl], past_k, past_v))
            new_kv.append((k[:, sl], v[:, sl]))
        out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)
        out = out.transpose(0, 1).reshape(t_all, self.heads * self.head_dim)
        return F.linear(out, self.o_proj), new_kv

    def _attend(self, q, k, v, past_k, past_v):
        """One sequence: q, k, v [heads or kv_heads, t, D] for its new tokens. Returns [heads, t, D]."""
        t = q.shape[1]
        keys = k if past_k is None else torch.cat([past_k, k], dim=1)
        values = v if past_v is None else torch.cat([past_v, v], dim=1)
        past = keys.shape[1] - t
        # GQA: query head h reads KV head h // groups, as transformers' repeat_kv does.
        groups = self.heads // self.kv_heads
        keys = keys.repeat_interleave(groups, dim=0)
        values = values.repeat_interleave(groups, dim=0)
        if t == 1:
            mask, causal = None, False  # one new token sees everything before it
        elif past == 0:
            mask, causal = None, True
        else:
            # is_causal aligns the triangle top-left, which is wrong once a prefix is cached:
            # new token i sits at position past+i and may see keys 0 … past+i.
            seen = torch.arange(past + t, device=q.device)
            mask, causal = seen[None, :] <= past + torch.arange(t, device=q.device)[:, None], False
        return F.scaled_dot_product_attention(
            q[None], keys[None], values[None], attn_mask=mask, is_causal=causal)[0]


def role_range(role: str):
    """B6 (bench/prereg/B6.md): a mixed step must keep its requests' roles. While a profiler records,
    one request's own work runs in `bellows.seq.<role>` (prefill or decode); ops shared by the
    packed batch stay outside. With no profiler this is a no-op, so serving and every B1 run do
    exactly what they did before. Also used by the batch engine for its per-request inputs."""
    if not torch.autograd._profiler_enabled():
        return contextlib.nullcontext()
    return torch.profiler.record_function(f"bellows.seq.{role}")


def _role_range(t: int, has_past: bool):
    """A decode feeds one new token after cached ones; anything else is a prefill (or resume)."""
    return role_range("decode" if t == 1 and has_past else "prefill")


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


class Layer(torch.nn.Module):
    def __init__(self, w: dict[str, torch.Tensor], c: Qwen3Config):
        super().__init__()
        sub = lambda prefix: {k[len(prefix):]: v for k, v in w.items() if k.startswith(prefix)}  # noqa: E731
        self.input_layernorm = RMSNorm(w["input_layernorm.weight"], c.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(w["post_attention_layernorm.weight"], c.rms_norm_eps)
        self.self_attn = Attention(sub("self_attn."), c)
        mlp = sub("mlp.")
        self.gate_proj = torch.nn.Parameter(mlp["gate_proj.weight"], requires_grad=False)
        self.up_proj = torch.nn.Parameter(mlp["up_proj.weight"], requires_grad=False)
        self.down_proj = torch.nn.Parameter(mlp["down_proj.weight"], requires_grad=False)

    def forward(self, x, cos, sin, segments):
        a, new_kv = self.self_attn(self.input_layernorm(x), cos, sin, segments)
        x = x + a
        h = self.post_attention_layernorm(x)
        x = x + F.linear(F.silu(F.linear(h, self.gate_proj)) * F.linear(h, self.up_proj),
                         self.down_proj)
        return x, new_kv


class Qwen3(torch.nn.Module):
    def __init__(self, config: Qwen3Config, weights: dict[str, torch.Tensor]):
        super().__init__()
        self.config = config
        self.embed_tokens = torch.nn.Parameter(weights["model.embed_tokens.weight"],
                                               requires_grad=False)
        self.layers = torch.nn.ModuleList(
            Layer({k[len(p):]: v for k, v in weights.items() if k.startswith(p)}, config)
            for p in (f"model.layers.{i}." for i in range(config.num_hidden_layers)))
        self.norm = RMSNorm(weights["model.norm.weight"], config.rms_norm_eps)
        # The stored head when the file has one, even if it differs from the embeddings: that is
        # what the oracle does (spec, M4). Otherwise the embeddings serve as the head.
        head = weights.get("lm_head.weight")
        self.lm_head = (self.embed_tokens if head is None
                        else torch.nn.Parameter(head, requires_grad=False))
        d = config.head_dim
        # Computed on CPU in fp32 exactly as transformers does, then moved; not in state_dict.
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, d, 2, dtype=torch.float) / d))
        self.register_buffer("inv_freq", inv_freq.to(self.embed_tokens.device), persistent=False)

    @property
    def device(self) -> torch.device:
        return self.embed_tokens.device

    @property
    def dtype(self) -> torch.dtype:
        return self.embed_tokens.dtype

    def new_cache(self, max_len: int) -> KVCache:
        return KVCache(self.config, max_len, self.dtype, self.device)

    def check_ids(self, input_ids) -> None:
        if not isinstance(input_ids, torch.Tensor) or input_ids.dtype not in INTEGER_DTYPES:
            raise ValueError("input_ids must be an integer tensor")
        if input_ids.dim() != 1 or input_ids.numel() == 0:
            raise ValueError(f"input_ids must be 1-D and non-empty, got shape {list(input_ids.shape)}")
        lo, hi = int(input_ids.min()), int(input_ids.max())
        if lo < 0 or hi >= self.config.vocab_size:
            raise ValueError(f"token ids must lie in [0, {self.config.vocab_size}), got {lo}..{hi}")

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, cache=None,
                *, all_logits: bool = False) -> torch.Tensor:
        """`cache` is a KVCache, a kv.block_table.PagedKVCache or None."""
        self.check_ids(input_ids)
        x = self._hidden([(input_ids, cache)])
        # The head runs on every row, then slices: a one-row matmul may round differently from
        # the full one, and M3 asks for the last row bit for bit.
        logits = F.linear(x, self.lm_head)
        return logits if all_logits else logits[-1:]

    @torch.no_grad()
    def forward_batch(self, batch) -> torch.Tensor:
        """One step over several sequences (3.1, ADR-014): `batch` lists (input_ids, cache) with
        distinct caches, each sequence's new tokens a prefill or a single decode token. Returns
        each sequence's last-position logits, [len(batch), V].

        The head runs on the last rows only: on all rows a 2,048-token prefill would need
        2,048 × 151,936 fp32 logits (1.2 GB). Each sequence's tokens are still computed exactly as
        in `forward` up to rounding from the different matmul row counts, which B1 judges."""
        if not batch:
            raise ValueError("batch is empty")
        if len({id(cache) for _, cache in batch}) != len(batch) or any(c is None for _, c in batch):
            raise ValueError("each sequence needs its own cache")
        for ids, cache in batch:
            with _role_range(ids.numel(), len(cache) > 0):   # per-request GPU min/max
                self.check_ids(ids)
        x = self._hidden(batch)
        last = torch.tensor([n - 1 for n in itertools.accumulate(ids.numel() for ids, _ in batch)],
                            device=self.device)
        return F.linear(x[last], self.lm_head)

    def _hidden(self, batch) -> torch.Tensor:
        """Final-norm hidden states [sum T, hidden] for (input_ids, cache or None) pairs."""
        starts = []
        for ids, cache in batch:
            starts.append(0 if cache is None else len(cache))
        # Reserve before any compute: too long or no free blocks fails here. A failure part way
        # leaves earlier caches holding blocks they will use on retry or free on release.
        for (ids, cache) in batch:
            if cache is not None:
                cache.reserve(ids.numel())

        aranges = []
        for s, (ids, _) in zip(starts, batch):
            with _role_range(ids.numel(), s > 0):
                aranges.append(torch.arange(s, s + ids.numel(), device=self.device,
                                            dtype=torch.float))
        positions = torch.cat(aranges)
        angles = positions[:, None] * self.inv_freq[None, :]
        angles = torch.cat((angles, angles), dim=-1)
        cos, sin = angles.cos().to(self.dtype)[None], angles.sin().to(self.dtype)[None]

        input_ids = torch.cat([ids.to(self.device, torch.long) for ids, _ in batch])
        x = F.embedding(input_ids, self.embed_tokens)
        new_kv = []
        for i, layer in enumerate(self.layers):
            segments = []
            for s, (ids, cache) in zip(starts, batch):
                with _role_range(ids.numel(), s > 0):
                    past = cache.past(i) if cache is not None and s > 0 else (None, None)
                segments.append((ids.numel(), *past))
            x, kv = layer(x, cos, sin, segments)
            new_kv.append(kv)
        # Write the caches only after every layer succeeded, so a failure leaves them as they were.
        for j, (ids, cache) in enumerate(batch):
            if cache is None:
                continue
            with _role_range(ids.numel(), starts[j] > 0):
                for i, kv in enumerate(new_kv):
                    cache.write(i, *kv[j])
            cache.advance(ids.numel())
        return self.norm(x)


def load(path: str | os.PathLike, *, dtype: torch.dtype = torch.float32,
         device: str | torch.device = "cpu") -> Qwen3:
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be torch.float32 or torch.bfloat16, got {dtype}")
    path = Path(path)
    config = read_config(path)
    model = Qwen3(config, read_weights(path, config, dtype, torch.device(device)))
    return model.eval()
