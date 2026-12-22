# Bellows

Sole developer: Hashith Alakunta.

A server that lets one small GPU answer many people at once. Bellows runs a language model in plain
PyTorch and handles two things itself: which requests run together, and where each one's memory goes.

It was built to understand and measure those mechanisms. For production, use vLLM: on the same laptop
it is about 8.5 times faster.

## Results

Measured on an RTX 4050 Laptop GPU (6 GB, capped at 60 W) with Qwen3-0.6B.

| What was measured | Result |
|---|---|
| Text per second with 16 people asking at once, compared with one at a time | **3.0×** (110 against 36 tokens/s) |
| Conversations that fit in the same memory, compared with reserving the maximum for each | **2×** (18 against 9) |
| Answers changed by batching, in the full-precision check | **0** |
| Compared with vLLM 0.34.0 | **0.12×** the throughput, and 10× longer between tokens |

- The memory gain comes from not reserving space up front. A design that reserves exactly what each
  request needs would also fit 18.
- At most 16 requests run at once. With 32 clients, the wait for a first token rises to 4.8 s.

No speed result counts until batched answers match one-at-a-time answers. That check caught 28 of 28
scheduler bugs planted to test it. Each benchmark was written down
[before it ran](bench/prereg), and the raw data is in [results](results).
[Full tables and conditions](docs/details.md#measured-results-phase-4)

## How it works

```
clients ──▶ HTTP server ──▶ waiting queue ──▶ scheduler ──▶ running batch ──▶ GPU, one step
   ▲                                             ▲                              │
   │                                    blocks of memory                        │
   └────────────────────── one token at a time ◀────────────────────────────────┘
```

- **Continuous batching:** new requests join between steps, so nobody waits for a whole group to finish.
- **Paged memory:** the model's working memory (its KV cache) is split into blocks of 16 tokens, taken
  only as an answer grows.
- **Preemption:** when memory runs out, the newest request gives its blocks back and continues later.
- **Cancelling:** when someone leaves mid-answer, their request stops and its memory is freed. In one
  check with six people leaving at once, that took 0.03 s. Before, the server spent 16 s finishing
  answers nobody would read.
- **Prefix caching:** requests that start with the same text share those blocks. On a shared 512-token
  opening, the typical wait for a first token fell from 55 ms to 42 ms.

The server also runs [Crucible](https://github.com/hashithhh/crucible), a 26M-parameter model trained
from scratch. All 4,096 compared tokens matched Crucible's own code.

## Run it

You need an NVIDIA GPU, the NVIDIA container runtime, and a downloaded Qwen3-0.6B folder.

```sh
BELLOWS_MODEL=~/models/qwen3-0.6b docker compose up
curl -N localhost:8000/generate -d '{"prompt": "Hello", "max_new_tokens": 32}' \
     -H 'content-type: application/json'
```

It also accepts plain completion requests from the OpenAI client library:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
print(client.completions.create(model="qwen3", prompt="Hello", max_tokens=32).choices[0].text)
```

**No GPU?** [Serve the 26M-parameter Crucible model on a CPU](docs/details.md#try-it-without-a-gpu).

When 256 requests are already waiting, new ones get a "try again" answer (HTTP 429).
`GET /metrics` reports queue depth, batch size and memory use for Prometheus.

## Read the code

| Part | File |
|---|---|
| Scheduler | [`src/bellows/scheduler.py`](src/bellows/scheduler.py) |
| Memory blocks | [`src/bellows/kv/allocator.py`](src/bellows/kv/allocator.py) |
| Batching engine | [`src/bellows/batch_engine.py`](src/bellows/batch_engine.py) |
| Correctness check | [`tests/b1`](tests/b1) |
| Design decisions | [`docs/decisions.md`](docs/decisions.md) |

Apache-2.0, see [LICENSE](LICENSE).
