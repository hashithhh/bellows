# The KV cache during decode: what is stored, how it grows, what it costs

An explainer for steps 1.3 and 1.4 (`engine.py`). It explains mechanisms and contains no code for
any Bellows module. Each claim has a source tag in brackets, and the tags are defined at the end.
The arithmetic is shown so it can be checked. Written on 2026-12-05.

## Why a cache works at all
Qwen3 attention is causal: each position attends only to itself and to earlier positions
[hf:215, 397]. Every other part of a layer works on each position separately (see the shape table
in `qwen3-layer-shapes.md`). So the keys and values at position p depend only on the tokens at
positions ≤ p. Appending a token changes none of them. They can be computed once and kept.

What is kept, per layer:
- the **keys after `k_norm` and after RoPE**;
- the **values**, straight from `v_proj`.

The update happens right after RoPE is applied [hf:245-253]. transformers' default cache appends
the new entries along the sequence axis [cache:136-137].

Generating a reply has two kinds of forward pass:
- **Prefill.** One pass over the T prompt tokens writes T positions per layer and returns logits.
  Only the last row is needed for the first token.
- **Decode.** Each pass takes one new token, writes one position per layer, and attends over every
  cached position.

## Size per token
Each token adds, per layer, keys and values for 8 KV heads of 128 numbers each [cfg]:
- per layer: 2 × 8 × 128 = 2,048 numbers;
- all 28 layers: 2,048 × 28 = 57,344 numbers per token [cfg; arithmetic].

| Cache dtype | Per token | 512 tokens | 4,096 tokens |
|---|---|---|---|
| bf16 (2 bytes) | 112 KiB | 56 MiB | 448 MiB |
| fp32 (4 bytes) | 224 KiB | 112 MiB | 896 MiB |

Grouped-query attention halves these numbers. With one KV head per query head (16), the cache
would be twice as large [cfg; gqa].

For scale, the weights:
- **As stored:** 751,632,384 parameters [hdr], so 1.40 GiB in bf16 and 2.80 GiB in fp32.
- **With one copy of the shared embedding** (see the tied-embeddings section of the shapes
  explainer): 596,049,920 parameters, so 1.11 GiB in bf16 and 2.22 GiB in fp32 [hdr; arithmetic].

The GPU reports 6,141 MiB in total [m]. I did not measure what the CUDA context, the allocator and
the activations take: **not measured here**.

## What a decode step touches (logical bytes)
At batch 1, a decode step uses every layer weight once and the whole output head once. From the
input embedding it looks up one row. That is about 596 M parameters: 1.11 GiB in bf16. Tying the
head to the embedding changes how much is *stored* (one copy instead of two), not what a step
uses: either way the step reads the full head and one input row. Attention also uses the whole
cache, n × 112 KiB in bf16 for n cached tokens [hf:190 (attention matmul); arithmetic].

These are logical bytes touched, counted from tensor sizes: what the maths needs, not measured
memory traffic. Caches, kernel fusion and re-reads change the real traffic. The weight bytes do
not depend on n, and the cache bytes grow linearly with it. The two counts are equal at
n ≈ 10,400 tokens in bf16 (1.11 GiB ÷ 112 KiB) [arithmetic].

Whether bytes read are what sets the step time on this GPU is a measurement for steps 1.4 and
later, not something this note can claim.

## The cost of growing by concatenation
transformers grows its cache with `torch.cat` at every step [cache:136-137]. `torch.cat` returns a
tensor in new storage [m]. So each decode step copies the entire cache so far, and the total
copying grows with the square of the length.

Example: 512 new tokens after a 512-token prompt, bf16 cache. The steps write caches of 513 to
1,024 tokens: 393,472 token-entries in total, × 112 KiB = 42.03 GiB of output written. To write
them, each `cat` also reads the previous cache (512 to 1,023 tokens: 392,960 entries, 41.97 GiB)
and the new entry (512 × 112 KiB = 56 MiB). So the growth alone moves about 84.06 GiB, read plus
written, before attention reads the cache at all. These are logical byte counts
[arithmetic], not measured traffic. *(Corrected 2026-12-05 after review: an earlier
version called the 42.0 GiB output "copying" and left out the reads.)* The
Phase 1 engine contract gives the engine a `max_len` and a fresh cache per request [spec-eng
line 16, E6]. How to lay out that cache is the owner's design. The contract does not dictate it.

## Positions are baked into the cached keys
Keys are cached after RoPE [hf:250-253], so each cached key already carries its absolute
position. The new token's query and key must be rotated with *its own* position: the number of
tokens before it, prompt included. Bellows' tests check this. In the validation on branch `cc/1.3`,
an engine that rotated every decode step as if it were position 0 failed E1, E4, E6 and S1.

## Where this leads (later phases, pointer only)
The PagedAttention paper says each request's KV cache is large and grows and shrinks dynamically.
Managed badly, that memory is lost to fragmentation and duplication, and the batch size is limited
by it. Paging the cache, as virtual memory pages RAM, reduces the waste to near zero [pa].
Bellows' block size (ADR-011) and its gather + SDPA plan (ADR-012) belong to that later work
[adr].

## Sources (all opened 2026-12-05)
- **[cfg] / [hdr]** `config.json` and the `model.safetensors` header of Qwen/Qwen3-0.6B at
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- **[hf:N]** transformers v5.26.0, tag commit `29794f6f32e02c53c7ef47e0435fe51e5dd569cb`,
  `src/transformers/models/qwen3/modeling_qwen3.py`, line N.
- **[cache:N]** The same commit, `src/transformers/cache_utils.py`, line N (`DynamicLayer.update`).
  Both installed files are byte-identical to the tagged commit (`cmp`).
- **[gqa]** Ainslie et al., arXiv:2305.13245, abstract.
- **[pa]** Kwon et al., *Efficient Memory Management for Large Language Model Serving with
  PagedAttention*, arXiv:2309.06180, abstract.
- **[adr]** Vault note "Bellows - Decisions": ADR-011 and ADR-012.
- **[spec-eng]** `docs/specs/engine.md` at `6044c0f`, on `main` since merge `385dcfc`: line 16
  and invariant E6.
- **[m]** Measured in this session: storage pointers before and after `torch.cat` (torch 2.15.0+cpu),
  and `nvidia-smi --query-gpu=memory.total` (a query, with no GPU compute).

## Self-check
1. How many bytes does one token add to the cache in bf16, and which three config values set that
   number?
2. Why can the cache keep the keys of earlier tokens unchanged when a new token arrives? Which
   property of the model makes that true?
3. Keys are cached after RoPE. What does that imply for the position used to rotate the next
   token's query and key?
4. transformers grows its cache with `torch.cat`. What does one decode step copy, and how does the
   total copying grow with the generation length?
5. At batch 1 with a bf16 cache, roughly how long must the context be before a decode step touches
   as many bytes of cache as of weights? Why does tying the head to the embedding not change that
   number, and why is it a count of logical bytes rather than of memory traffic?
