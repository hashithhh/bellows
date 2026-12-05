# Why the reference runs in fp32, and what "match" means in B1

An explainer for steps 1.2 to 1.5 (`reference.py` and the B1 gate). It explains mechanisms and
contains no code for any Bellows module. Each claim has a source tag in brackets, and the tags are
defined at the end. Written on 2026-12-05.

## Where this comes from
ADR-007 says Bellows writes its own forward pass and uses transformers only as a test oracle
[adr]. ADR-008 splits B1 into two tiers:
- **B1-strict:** token-identical in fp32 on a fixed prompt set.
- **B1-bf16:** a divergence is allowed only where the reference's margin between its top-1 and
  top-2 logits is below ε. ε is fixed before the first run, and every case is counted [adr].

The pre-registration in `docs/prereg/B1.md` (branch `cc/1.0`, awaiting Hashith's sign-off) names
three parties [b1 §3]:
- **E**, the engine, over HTTP;
- **R**, `reference.py`: fp32, no cache;
- **O**, transformers: fp32, eager attention, `use_cache=False`.

It compares E with R, E with O, and R with O.

## What fp32 buys
Measured with torch 2.15 [m]:

| dtype | bits | eps (gap above 1.0) | largest finite | smallest normal |
|---|---|---|---|---|
| fp32 | 32 | 1.19e-7 (2⁻²³) | 3.40e38 | 1.18e-38 |
| bf16 | 16 | 7.81e-3 (2⁻⁷) | 3.39e38 | 1.18e-38 |
| fp16 | 16 | 9.77e-4 (2⁻¹⁰) | 65,504 | 6.10e-5 |

bf16 and fp32 share the range of *normal* numbers: the smallest normal is the same, and the
largest finite values differ only slightly. Below that range they differ: the smallest positive
subnormal is 9.18e-41 in bf16 and 1.40e-45 in fp32 [m]. For normal values with the same exponent,
bf16's spacing (and its eps) is 2¹⁶ = 65,536 times larger. fp16 has finer spacing than bf16 and a
far smaller range.

The checkpoint is stored in bf16 [hdr; cfg `torch_dtype`]. Every bf16 value survives a round trip
through fp32 unchanged: I checked all 65,282 non-NaN bf16 bit patterns [m]. So an fp32 reference
computes with exactly the trained weights. What it rounds are the intermediate results. For a
normal value, each rounding is 2¹⁶ times finer than bf16's at the same magnitude. fp64 would be finer still.
ADR-008 chose fp32 for the strict tier [adr]: that is a decision, not a limit of the hardware.

## fp32 is still not exact, so B1 compares tokens, not logits
PyTorch makes no bitwise guarantees [pt]:
- Floating-point addition is not associative, so the order of operations changes the result.
- Results are not guaranteed to be bitwise identical across releases, platforms, or CPU and GPU.
- A batched op is not guaranteed to match the same op on one batch element.
- An op on a slice is not guaranteed to match the slice of the op on the full tensor.

E (a cache, one new token per step) and R (the whole prefix recomputed each step) do the same
mathematics in different orders. Their logits can differ in the last bits even when both are
correct.

That is why B1-strict compares the **argmax token** at each step, not the logits [adr; b1 §5]. It
can still fail for a correct engine when the top two logits are nearly tied. The closer they are,
the smaller the rounding difference that can swap them. fp32 rounds each step more finely, but
2¹⁶ is the ratio for one rounding, not for the logits. How far two correct forward paths end up
apart depends on the model, the kernels and the order of operations, and no fixed ratio predicts
it. B1 measures it instead: the calibration run records the smallest fp32 margins and any fp32
divergence before the gate runs [b1 §6]. The bf16 tier exists for the near-tie case: it allows a
swap only below a margin fixed in advance [adr]. *(Corrected 2026-12-05 after review: an
earlier version applied the 2¹⁶ spacing ratio to end-to-end logit differences.)*

## Three switches that quietly change the arithmetic
1. **TF32.** On NVIDIA Ampere and later GPUs, PyTorch can run fp32 matmuls on TF32 tensor cores.
   These read only the first 10 mantissa bits of each input. TF32 is off by default for matmuls
   and on for convolutions. It is controlled by `torch.backends.cuda.matmul.fp32_precision`
   (`"tf32"` or `"ieee"`), and `allow_tf32` is being deprecated [pt]. This machine reports an RTX
   4050 Laptop GPU with compute capability 8.9 [m]. That it counts as "Ampere or later" for TF32
   is **not verified** in this session. It does not matter for B1: every party records its TF32
   settings, and TF32 in any party makes the run **invalid**, not failed [b1 §5].
2. **bf16 reduced-precision reductions in GEMMs.** PyTorch lets some GPUs truncate intermediate
   sums to reduced precision. For bf16 this is **on by default**
   (`allow_bf16_reduced_precision_reduction`) [pt]. It affects a bf16 engine, not R.
3. **SDPA math backend.** With fp16 or bf16 inputs it upcasts to fp32 by default [pt].

transformers also mixes precisions. Even when the model is bf16, it computes RMSNorm in fp32
[hf:60-63], attention softmax in fp32 [hf:194] and RoPE angles in fp32 [hf:124]. Then it casts cos
and sin down to the activations' dtype [hf:129]. In O, which is fp32, all of these are no-ops.
In a bf16 engine, each choice of where to upcast moves the logits a little.

## Why R has no cache
R recomputes the whole sequence at every step, and its tests fail if it ever creates a cache
[spec-ref R2]. If E and R both used a cache, one cache bug could be in both, and E judged by R
would not see it. O is a third, independent implementation, so B1 also judges E by O and R by O
[b1 §3]. The price is that step i recomputes the prompt plus i tokens. At Phase 1 sizes that is
acceptable.

## Sources (all opened 2026-12-05)
- **[adr]** Vault note "Bellows - Decisions": ADR-007 and ADR-008, accepted 2026-12-05.
- **[b1]** `docs/prereg/B1.md` on branch `cc/1.0-b1-prereg` at `6e5d55b`: §3 parties, §5 tiers and
  arithmetic policy (TF32 included), §6 calibration. Not on main; the pre-registration awaits
  sign-off.
- **[spec-ref]** `docs/specs/reference.md` at `ae8a13e`, on `main` since merge `8bdac56`,
  invariant R2.
- **[pt]** PyTorch 2.15 documentation, "Numerical accuracy": introduction, batched and slice
  computations, TF32, reduced-precision reduction for FP16/BF16 GEMMs and in SDPA.
- **[hf:N]** transformers v5.26.0, tag commit `29794f6f32e02c53c7ef47e0435fe51e5dd569cb`,
  `src/transformers/models/qwen3/modeling_qwen3.py`, line N (installed copy byte-identical to it).
- **[cfg] / [hdr]** `config.json` and the `model.safetensors` header of Qwen/Qwen3-0.6B at
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- **[m]** Measured on 2026-12-05: `torch.finfo` with torch 2.15.0+cpu; the smallest positive
  subnormal of each dtype, read as the value of bit pattern 1; a bf16 → fp32 → bf16
  round trip over all 65,536 bit patterns; `nvidia-smi --query-gpu=name,compute_cap` (a query,
  with no GPU compute).

## Self-check
1. Why can the fp32 reference use the bf16 checkpoint without losing anything, and what does it
   round that the checkpoint does not?
2. E and R are both fp32 and both correct. Give two reasons their logits can still differ in the
   last bits.
3. Why does B1-strict compare argmax tokens rather than logits? When can it still fail for a
   correct engine?
4. Why is a run with TF32 *invalid* rather than *failed*?
5. Why doesn't R use a KV cache, even though one would make B1 runs much faster?
