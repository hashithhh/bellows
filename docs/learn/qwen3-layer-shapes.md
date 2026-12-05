# Qwen3-0.6B: what one forward pass does to the shapes

An explainer for step 1.2 (`model/qwen3.py`). It explains mechanisms and contains no code for any
Bellows module. Each claim has a source tag in brackets, and the tags are defined at the end.
Written on 2026-12-05.

## The numbers behind every shape

These values come from `config.json` at the pinned revision [cfg]:

| Key | Value | What it fixes |
|---|---|---|
| `vocab_size` | 151,936 | rows of the embedding and of `lm_head` |
| `hidden_size` | 1,024 | width of the residual stream |
| `num_hidden_layers` | 28 | decoder layers |
| `num_attention_heads` | 16 | query heads |
| `num_key_value_heads` | 8 | key/value heads |
| `head_dim` | 128 | width of every head |
| `intermediate_size` | 3,072 | MLP width |
| `rms_norm_eps` | 1e-6 | every RMSNorm |
| `rope_theta` | 1,000,000 | RoPE frequencies |
| `tie_word_embeddings` | true | output projection shares the embedding |
| `hidden_act` | silu | MLP gate |

The checkpoint agrees. It holds 311 tensors, all BF16, with 751,632,384 parameters in total
[hdr]. Each layer has 11 tensors, and there are 3 more outside the layers: 28 × 11 + 3 = 311
[hdr].

**Trap: `head_dim` is not `hidden_size / num_attention_heads`.** 1,024 / 16 = 64, but `head_dim`
is 128 [cfg]. The 16 query heads together are 2,048 wide, twice the residual stream. So `q_proj`
is [2048, 1024] and `o_proj` is [1024, 2048] [hdr]. transformers reads `head_dim` from the config
and divides only when the key is missing [hf:211]. A model that divides builds a `q_proj` of
[1024, 1024], and the checkpoint's tensor does not fit it. The tiny test config sets the same trap
on purpose: 4 heads × 32 = 128 ≠ `hidden_size` 64 (`tests/support.py` on branch `cc/1.5`).

## One layer, step by step

This is a sequence of T tokens, batch 1. Weight shapes are [out, in], as stored [hdr]. The order
of the steps follows transformers [hf:288-317].

| Step | Output | Weight | Source |
|---|---|---|---|
| embedding lookup (before layer 0) | [T, 1024] | `embed_tokens` [151936, 1024] | hf:375, hdr |
| `input_layernorm` (RMSNorm) | [T, 1024] | [1024] | hf:284 |
| `q_proj`, split into heads | [T, 16, 128] | [2048, 1024] | hf:243-245 |
| `k_proj` and `v_proj`, split into heads | [T, 8, 128] each | [1024, 1024] each | hf:246-247 |
| `q_norm` and `k_norm`: RMSNorm per head, over 128 | unchanged | [128] each | hf:229-230, 245-246 |
| RoPE on q and k (not v) | unchanged | none | hf:250 |
| attention: each pair of query heads reads one KV head | [T, 16, 128] | none | hf:187-197 |
| `o_proj` | [T, 1024] | [1024, 2048] | hdr |
| add the residual | [T, 1024] | | hf:310 |
| `post_attention_layernorm` (RMSNorm) | [T, 1024] | [1024] | hf:285 |
| SwiGLU MLP | [T, 3072] inside, [T, 1024] out | gate and up [3072, 1024]; down [1024, 3072] | hf:76-82 |
| add the residual | [T, 1024] | | hf:316 |

After the 28th layer, a final RMSNorm [hf:349] feeds `lm_head`, which gives [T, 151936] logits
[hf:484].

## The mechanisms, one at a time

### Pre-norm RMSNorm
Qwen3 uses RMSNorm with pre-normalization [q3 §2]. Each sublayer normalizes its input, and the
residual adds back the stream as it was before the norm [hf:288-317]. RMSNorm divides by the
root mean square over the last dimension, with eps inside the root, and multiplies by a learned
weight. It does not subtract the mean [hf:59-64].

transformers does this arithmetic in fp32 whatever the input dtype. It casts back to the input
dtype *before* the weight multiply [hf:60-64]. In an fp32 reference the order makes no
difference. In a bf16 engine it changes where the rounding happens.

### Grouped-query attention (GQA)
GQA uses an intermediate number of key/value heads: more than one, fewer than the query heads
[gqa]. Qwen3-0.6B has 16 query heads and 8 KV heads [cfg; q3 Table 1], so 2 query heads share
each KV head [hf:212]. transformers makes the sharing explicit by repeating each KV head along the
head axis before the matmul. It *interleaves*: KV head j serves query heads 2j and 2j+1, so query
head h reads KV head h // 2 [hf:165-175].

Tiling would be wrong: j → j and j + 8. With 2 KV heads in the tiny config, interleaving gives the
order 0, 0, 1, 1 and tiling gives 0, 1, 0, 1, so the two are not the same [hf:165-175;
`tests/support.py`]. For serving, the point is that the cache holds 8 heads per layer, not 16
(see `kv-cache-growth.md`).

### RoPE
RoPE encodes absolute position with a rotation matrix, so the attention score depends on relative
position [rope]. In transformers:
- There are 64 frequencies, θ^(−2i/128) for i = 0…63, with θ = 1,000,000 [hf:119; cfg]. Each
  angle is position × frequency, computed in fp32 [hf:124].
- The 64 angles are repeated to fill 128 dimensions [hf:125]. Each dimension i is rotated together
  with dimension i + 64, so `rotate_half` splits the head into two halves [hf:132-137, 160-161].
- The RoPE paper's own formulation pairs adjacent dimensions. I did not open the paper body in this
  session: **not verified**. Whatever the checkpoint expects, B1 uses transformers as the judge
  (O), so match [hf:132-137].
- cos and sin are cast to the activations' dtype [hf:129]. In bf16 the rotation itself is rounded.
- RoPE rotates q and k after QK-norm [hf:245-250]. The cache stores keys after RoPE [hf:250-253].

Qwen raised the RoPE base from 10,000 to 1,000,000 during long-context pre-training [q3 §3.2]. Bellows'
validation of its own tests (branch `cc/1.3`) gives an example of a position bug. An engine that
restarts positions at 0 on each decode step failed E1, E4, E6 and S1.

### QK-norm
Qwen3 drops Qwen2's QKV bias and adds QK-Norm "to ensure stable training" [q3 §2]. In
transformers it is an RMSNorm over the 128 dimensions of each head, with weight [128]. It is
applied to q and k after the projection and before RoPE [hf:229-230, 245-246; hdr]. Attention has
no bias at all: `attention_bias` is false [cfg], and the checkpoint has no bias tensors [hdr].

### SwiGLU MLP
A gated linear unit multiplies two linear projections element by element, one of them first passed
through a nonlinearity. The GLU variants change that nonlinearity [glu]. Qwen3 uses SwiGLU
[q3 §2]. The gate projection goes through SiLU [cfg], is multiplied element-wise by the up
projection, and `down_proj` maps 3,072 back to 1,024 [hf:76-82]. None of the three has a bias
[hf:76-78].

### Tied embeddings
`tie_word_embeddings` is true [cfg], and the report lists "Tie Embedding: Yes" for 0.6B
[q3 Table 1]. transformers declares `lm_head.weight` tied to `model.embed_tokens.weight` [hf:426].

The checkpoint still stores **both** tensors, each [151936, 1024] [hdr]. I compared the first
8 MiB and the last 8 MiB of their raw bytes (each tensor is 311,164,928 bytes), and they were
identical [m]. I did not compare the middle: **not verified**.

What the oracle does with two stored tensors: transformers ties them only if they are equal. If
both are in the checkpoint and differ, it logs that it "will NOT tie them" and keeps each tensor
as stored, so its output head is the stored `lm_head.weight` [mu:2566-2587]. Bellows' model
contract says the same: use the stored `lm_head.weight` when the file has one (docs/specs/
model-qwen3.md, Semantics). So if the two tensors differ, the oracle and a loader that keeps to
the contract still agree. A loader that ties them anyway, using the embedding as the head, would
disagree with the oracle, and B1's R-by-O comparison would catch it. *(Corrected 2026-12-05 after
review: an earlier version said the oracle would tie two differing tensors.)*

The duplicate also explains the name. 751,632,384 − 151,936 × 1,024 = 596,049,920 parameters
without the second copy, which is the "0.6B" [hdr, arithmetic].

### Vocabulary padding
The embedding has 151,936 rows [cfg], but the tokenizer has 151,669 ids, 0 to 151,668 [m; the
report gives the same 151,669, q3 §2]. So 267 rows have no token, yet their logits are still
computed. A greedy argmax could in principle pick one, and decoding it would give no text. I did
not check whether the trained weights ever do this: **not verified**.

Context length: the report says 32K for 0.6B [q3 Table 1], but `max_position_embeddings` is 40,960
[cfg]. They disagree. Phase 1 prompts are nowhere near either.

## Sources (all opened 2026-12-05)
- **[cfg]** `config.json`, Qwen/Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca`.
- **[hdr]** `model.safetensors` header at the same revision, read with HTTP range requests (35,552
  header bytes): tensor names, dtypes and shapes.
- **[hf:N]** transformers v5.26.0, tag commit `29794f6f32e02c53c7ef47e0435fe51e5dd569cb`,
  `src/transformers/models/qwen3/modeling_qwen3.py`, line N. The installed copy is byte-identical
  to the file at that commit (`cmp`).
- **[mu:N]** transformers v5.26.0 at the same tag commit, `src/transformers/modeling_utils.py`,
  line N (`tie_weights`). Fetched at the tag and byte-identical to the installed copy (`cmp`).
- **[q3]** Qwen Team, *Qwen3 Technical Report*, arXiv:2505.09388v1: §2 (architecture, tokenizer),
  Table 1, §3.2 (RoPE base).
- **[gqa]** Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from
  Multi-Head Checkpoints*, arXiv:2305.13245, abstract.
- **[rope]** Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*,
  arXiv:2104.09864, abstract.
- **[glu]** Shazeer, *GLU Variants Improve Transformer*, arXiv:2002.05202, abstract.
- **[m]** Measured in this session: byte comparison of the two tensors (range requests at the pinned
  revision), and the tokenizer's vocabulary size with tokenizers 0.23.3 on the pinned `tokenizer.json`.

## Self-check
1. `q_proj` is [2048, 1024]. Why isn't it [1024, 1024], and which other weight shape follows from
   the same fact?
2. Which KV head does query head 11 read? Why does the tiny test config (4 query heads, 2 KV heads)
   make "tile instead of interleave" a visible bug, when 1 KV head would hide it?
3. Where does QK-norm sit relative to RoPE, and over which dimension does it normalise?
4. The checkpoint stores both `lm_head.weight` and `embed_tokens.weight`. Which one does the oracle
   use as its output head if they differ, and which B1 comparison catches a loader that ties them
   anyway?
5. In a bf16 forward, name two places where transformers computes in fp32 anyway, and one where it
   rounds to bf16 before the result is used.
