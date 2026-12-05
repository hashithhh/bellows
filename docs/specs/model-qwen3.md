# Spec: `src/bellows/model/qwen3.py` (Phase 1, owner: Hashith)

Contract, not design. It names what the module must do and how the tests hold it to that. How
it does it is Hashith's. Proposed on 2026-12-05. Hashith may change any signature
before he starts; the tests change with it in the same commit.

ADR-007: Bellows runs its own Qwen3 forward pass on HF safetensors weights; transformers is a
test oracle only. Phase 1 adds a contiguous KV cache for one sequence (Walkthrough §3).
Phase 2 replaces that cache.

## Interface (signatures only)

```python
def load(path: str | os.PathLike, *, dtype: torch.dtype = torch.float32,
         device: str | torch.device = "cpu") -> Qwen3: ...

class Qwen3(torch.nn.Module):
    config: Qwen3Config
    def new_cache(self, max_len: int) -> KVCache: ...
    def forward(self, input_ids: torch.Tensor, cache: KVCache | None = None,
                *, all_logits: bool = False) -> torch.Tensor: ...

class KVCache:
    max_len: int
    def __len__(self) -> int: ...          # tokens stored so far

@dataclass(frozen=True)
class Qwen3Config: ...                     # fields named as in config.json
```

`path` is a directory holding `config.json` and one `model.safetensors`, laid out like the pinned
checkpoint (`Qwen/Qwen3-0.6B` @ `c1899de2…`).

## Semantics

- `input_ids`: 1-D integer tensor `[T]`, `T ≥ 1`, one sequence.
- No cache: the tokens sit at positions `0 … T-1`, with causal attention.
- With a cache holding `L` tokens: the new tokens sit at positions `L … L+T-1`, and each one attends
  to all `L` cached tokens and to the new tokens at or before it. On return the cache holds `L+T`.
- Returns logits: `[1, V]` for the last position by default, `[T, V]` with `all_logits=True`.
  *Proposed:* in the model's dtype, as transformers does (`modeling_qwen3.py:484`, no upcast).
- No autograd: returned tensors do not require grad.
- The output head is the stored `lm_head.weight` when the file has one, otherwise
  `model.embed_tokens.weight`. This is what the oracle does: transformers 5.26.0 ties the two only
  when `lm_head.weight` is absent or equal, and uses a stored, different one as is (checked
  2026-12-05 on a tiny checkpoint).

## The checkpoint contract (pinned file, read from its header on 2026-12-05)

311 tensors, all bf16 = 28 layers × 11 + 3. `load` casts them to `dtype`.

| Tensor | Shape (real) | Shape (CI tiny model) |
|---|---|---|
| `model.embed_tokens.weight`, `lm_head.weight` | `[151936, 1024]` | `[512, 64]` |
| `model.norm.weight` | `[1024]` | `[64]` |
| `model.layers.{i}.input_layernorm.weight`, `.post_attention_layernorm.weight` | `[1024]` | `[64]` |
| `model.layers.{i}.self_attn.q_proj.weight` | `[2048, 1024]` | `[128, 64]` |
| `model.layers.{i}.self_attn.{k,v}_proj.weight` | `[1024, 1024]` | `[64, 64]` |
| `model.layers.{i}.self_attn.o_proj.weight` | `[1024, 2048]` | `[64, 128]` |
| `model.layers.{i}.self_attn.{q,k}_norm.weight` | `[128]` | `[32]` |
| `model.layers.{i}.mlp.{gate,up}_proj.weight` | `[3072, 1024]` | `[128, 64]` |
| `model.layers.{i}.mlp.down_proj.weight` | `[1024, 3072]` | `[64, 128]` |

The query width is `num_attention_heads × head_dim` (2048), not `hidden_size` (1024). The CI model
keeps that mismatch (4 × 32 = 128 against a hidden size of 64), so a forward pass that assumes
`head_dim = hidden_size / heads` fails CI.

Config keys come from the pinned `config.json` (transformers 4.51 format: `rope_theta` at the top
level, `rope_scaling: null`). transformers 5.26 writes `rope_parameters` instead, so the CI fixture
writes the 4.51 format itself.

KV memory, for planning: 2 × 28 layers × 8 KV heads × 128 × bytes per element = 112 KiB per token
in bf16 and 224 KiB in fp32 (Architecture).

## Invariants and the tests that hold them (`tests/contract/test_model_qwen3.py`)

| # | Invariant | Test |
|---|---|---|
| M1 | Without a cache, all-position logits equal transformers' (fp32, eager) for the same directory | `test_m1_matches_oracle_without_cache` |
| M2 | Feeding a sequence through one cache in any chunking gives, at every position, the logits of the no-cache pass | `test_m2_cache_chunkings_match_no_cache` (chunkings `[T]`, `[20,1,1,…]`, `[7,13,1,…]`, `[1,1,…]`) |
| M3 | The default return is the last row of `all_logits=True` | `test_m3_default_is_last_position` |
| M4 | Head: works with no stored `lm_head.weight`; with a stored, different one, it matches the oracle | `test_m4_head_without_lm_head`, `test_m4_head_stored_differs` |
| M5 | Deterministic on CPU, and the no-cache path keeps no state between calls | `test_m5_deterministic_and_stateless` |
| M6 | Outputs do not require grad | `test_m6_no_grad` |
| M7 | `dtype=torch.bfloat16` loads bf16 parameters and returns bf16 logits | `test_m7_bf16_load` |

Tolerance: `torch.testing.assert_close(rtol=1e-5, atol=1e-5)` in fp32 on the CI model. The gap
it leaves: transformers' own cached and uncached logits differ by at most 3.6e-7 on this fixture,
while the smallest greedy margin over 32 steps is 0.014. The numbers come from a CPU run on
2026-12-05 with `initializer_range=0.02`, seed 0. A real bug (wrong RoPE, wrong GQA map, missing
QK-norm) moves logits by orders of magnitude more. Never raise a tolerance to make a test pass: if
an honest implementation misses by a hair, report the measured maximum difference.

## Failure modes (each one raises, with the state unchanged)

| # | Condition | Behaviour | Test |
|---|---|---|---|
| F1 | `len(cache) + T > cache.max_len` | `ValueError`; cache length unchanged | `test_f1_cache_overflow` |
| F2 | `input_ids` not 1-D, empty, not integer, or any id outside `[0, vocab_size)` | `ValueError` before any compute; cache unchanged | `test_f2_bad_input_ids` |
| F3 | Config the module does not implement: `rope_scaling` not null, `use_sliding_window` true, `attention_bias` true | `ValueError` naming the key | `test_f3_unsupported_config` |
| F4 | A tensor missing, of the wrong shape, or unexpected | `ValueError` naming the tensor (and both shapes for a mismatch) | `test_f4_missing_tensor`, `test_f4_wrong_shape`, `test_f4_unexpected_tensor` |
| F5 | `dtype` other than float32 or bfloat16 | `ValueError` | `test_f5_bad_dtype` |

Out of scope for Phase 1: batches of sequences, paged cache, sharded checkpoints, sampling, GPU
tests (the GPU check is B1, docs/prereg/B1.md).

## How the tests run

They skip themselves until the module and its dependencies exist (`pytest.importorskip`), so CI
stays green. Fixture: `tests/conftest.py::tiny_checkpoint`, a 2-layer model with random weights
(seed 0) written in the pinned checkpoint's format. It stores `lm_head.weight` (equal to the
embeddings), because the real file stores one too; whether the real one equals its embeddings is
not verified. Norm weights are randomised around 1, so a norm whose weight is never applied
fails M1. Oracle: transformers `Qwen3ForCausalLM.from_pretrained(dir,
dtype=torch.float32, attn_implementation="eager")`, called through `forward`, never `generate()`.
