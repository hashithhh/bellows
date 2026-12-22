# Constants and the decisions behind them

Definition of shipped, item 3: every constant has an ADR. The ADRs themselves live in the
project notes (Bellows - Decisions); this table says which one covers each constant in the code.

| Constant | Value | Where | ADR | Status |
|---|---|---|---|---|
| KV block size | 16 tokens | `bellows.serve.BLOCK_SIZE`, every bench driver | ADR-011 | accepted |
| Attention | gather blocks, then SDPA | `model/qwen3.py` `_attend` | ADR-012, ADR-015 | accepted (FlexAttention unused, ADR-015 closed) |
| Preemption | recompute, requeue by arrival | `scheduler.py` | ADR-013 | accepted |
| One mixed prefill + decode step, no chunked prefill | — | `scheduler.py`, `forward_batch` | ADR-014 | accepted |
| Max batch | 16 sequences | `bellows.serve.MAX_BATCH`, `BatchEngine(max_batch=)` | ADR-019 | accepted |
| Prefill token budget | max context | `BatchEngine(token_budget=None)` | ADR-019 | accepted |
| Queue policy | strict FCFS, newest-arrival victim | `scheduler.py` | ADR-019 | accepted |
| Served KV pool | 320 blocks | `bellows.serve.KV_BLOCKS` | ADR-020 | accepted |
| Longest waiting line | 256 requests, then 429 | `bellows.serve.MAX_WAITING` | none yet | chosen 2026-12-22, not measured |
| Sampling | greedy only | `server.GenerateBody` and `CompletionBody` refuse sampling fields | ADR-010 | accepted |
| Served dtype | Qwen3 bf16; Crucible fp32 | `bellows.serve.load` | ADR-016, ADR-021 | accepted |
| Default served max length | model context, at most 2,048 | `bellows.serve.load` | ADR-020 | accepted |
| B1 bf16 near-tie ε | 1.9 | `docs/prereg/B1.md` | ADR-008 | accepted |
| Measurement power cap | 60 W, Dynamic Boost off | `scripts/measurement.py` | recorded in every prereg | — |
