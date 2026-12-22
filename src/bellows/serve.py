"""Run Bellows as a server: `python -m bellows.serve --model-dir <dir>` (what `docker compose up`
runs). One model per process, picked by its directory:

- a converted Crucible directory (config.json says "architecture": "crucible",
  scripts/convert_crucible.py): fp32 (B10, ADR-021), context 512, EOS from config.json;
- otherwise a Hugging Face Qwen3 directory (config.json, model.safetensors, tokenizer.json,
  generation_config.json): bf16, as every Phase 4 number was measured.

The engine is the continuous-batching BatchEngine with a paged pool, with the measured
defaults: 16-token blocks (ADR-011), max batch 16 (ADR-019), prefill budget = max context
(ADR-019), prefix caching off (B1 at batch > 1 was gated with it off, B1-batch §1). Endpoints:
POST /generate (SSE), POST /v1/completions, GET /v1/models, GET /health, GET /metrics
(docs/specs/server.md, metrics.md).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BLOCK_SIZE = 16          # ADR-011
MAX_BATCH = 16           # ADR-019
KV_BLOCKS = 320          # ADR-020: the pool every Phase 4 throughput number used
MAX_WAITING = 256        # requests waiting before a new one gets 429 (docs/decisions.md)


class HFCodec:
    """docs/specs/server.md's codec for a Hugging Face tokenizer.json: raw text, no special
    tokens added, none skipped on decode (as scripts/b1_gpu.Codec, which B1 gated)."""

    def __init__(self, model_dir):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)


def load(model_dir: Path, device: str, max_len: int | None):
    """(model, codec, eos ids, max_len) for the model in `model_dir`."""
    import torch

    config = json.loads((model_dir / "config.json").read_text())
    if config.get("architecture") == "crucible":
        from bellows.model import crucible

        model = crucible.load(model_dir, dtype=torch.float32, device=device)
        codec = crucible.Codec(model_dir)
        eos = {codec.eos_id}
    else:
        from bellows.model import qwen3

        model = qwen3.load(model_dir, dtype=torch.bfloat16, device=device)
        codec = HFCodec(model_dir)
        eos = json.loads((model_dir / "generation_config.json").read_text())["eos_token_id"]
        eos = set(eos if isinstance(eos, list) else [eos])
    context = model.config.max_position_embeddings
    if max_len is not None and max_len > context:
        raise ValueError(f"--max-len {max_len} is longer than the model's context {context}")
    # Qwen3's 40,960-token context would make one request's worst case larger than the pool;
    # 2,048 is the max context every Phase 4 number used.
    return model, codec, eos, max_len or min(context, 2048)


def build(model_dir, *, device="cuda", kv_blocks=KV_BLOCKS, max_len=None,
          max_waiting=MAX_WAITING):
    """(app, engine), the engine not yet started."""
    from bellows.batch_engine import BatchEngine
    from bellows.kv.allocator import KVPool
    from bellows.server import create_app

    model, codec, eos, max_len = load(Path(model_dir), device, max_len)
    pool = KVPool(model.config, kv_blocks, block_size=BLOCK_SIZE, dtype=model.dtype,
                  device=device)
    engine = BatchEngine(model, max_len=max_len, eos_ids=eos, kv_pool=pool,
                         max_batch=MAX_BATCH)
    app = create_app(engine, codec, model_name=Path(model_dir).resolve().name,
                     max_waiting=max_waiting)
    return app, engine


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--kv-blocks", type=int, default=KV_BLOCKS)
    parser.add_argument("--max-len", type=int, default=None,
                        help="longest prompt + output per request (default: the model's context, "
                             "at most 2,048)")
    parser.add_argument("--max-waiting", type=int, default=MAX_WAITING,
                        help="answer 429 while this many requests already wait")
    args = parser.parse_args(argv)
    import uvicorn

    app, engine = build(args.model_dir, device=args.device, kv_blocks=args.kv_blocks,
                        max_len=args.max_len, max_waiting=args.max_waiting)
    engine.start()
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        engine.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
