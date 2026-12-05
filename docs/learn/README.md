# docs/learn: explainers for Phase 1

These explain the mechanisms behind each Phase 1 owner module. None of them contains code for a
Bellows module: they tell you why, and the specs in `docs/specs/` give the contract. Every claim
carries a source tag, defined at the end of its file. A claim I could not check at its source is
marked **not verified**. Each explainer ends with five self-check questions.

| Read before | File | Covers |
|---|---|---|
| 1.2 `model/qwen3.py` | `qwen3-layer-shapes.md` | config numbers, one layer's shapes, pre-norm RMSNorm, GQA, RoPE, QK-norm, SwiGLU, tied embeddings, vocabulary padding |
| 1.2 `reference.py`, 1.5 B1 | `fp32-reference.md` | what fp32 buys over bf16, why B1 compares tokens, TF32 and other precision switches, why R has no cache |
| 1.3 `engine.py` | `kv-cache-growth.md` | what is cached and why it works, bytes per token, read cost per decode step, growth by concatenation, positions in cached keys |
| 1.3 `engine.py` and `server.py` | `sse-engine-thread.md` | why a forward pass needs its own thread (ADR-009), crossing from thread to event loop, the SSE wire format, why text is held back |

Pins used throughout:
- Qwen/Qwen3-0.6B at `c1899de289a04d12100db370d81485cdf75e47ca`.
- transformers v5.26.0 at `29794f6f32e02c53c7ef47e0435fe51e5dd569cb`.
- httpx 0.29.0 at `c894c553dbbc6ecc25843d9ea8159a1e826f01d3`.
- torch 2.15.0 and tokenizers 0.23.3.

Citations of `cc/1.2` and `cc/1.3` files point at commits now on `main` (merged at `8bdac56` and
`385dcfc`). `docs/prereg/B1.md` is still on the unmerged `cc/1.0`; its line and section numbers
are that branch's.

Written on 2026-12-05 (backlog C3). Backlog item X9 is meant to re-check every claim at
its source.
