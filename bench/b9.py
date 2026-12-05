"""B9: TTFT with and without a shared prefix (bench/prereg/B9.md).

Run under scripts/measurement.py with --warmup 3 --n 20. The parent launches one D7 party (bf16,
backend B) that loads the model once, runs two engines on it, each with its own 256-block pool
(`off`: no prefix cache; `on`: prefix cache), each behind its own loopback HTTP server, and drives
both from a client in the same process. One sample row per round: both arms' primer and measured
request, arm order alternating, starting with `off`.
"""

import argparse
import asyncio
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time

BLOCK_SIZE, BLOCKS, MAX_CONTEXT = 16, 256, 2048
PRIMER = " hello" * 512 + " world" * 128
MEASURED = " hello" * 640
PRIMER_IDS = (23811,) * 512 + (1879,) * 128  # B9.md §2, checked on the pinned tokenizer
MEASURED_IDS = (23811,) * 640
SHARED_BLOCKS = 32
MEASURED_TOKENS = 32
WARMUP, N = 3, 20
DEADLINE_S = 120


async def stream(base_url, prompt, max_new_tokens):
    """One request on a fresh connection, opened before the clock starts. Returns
    (send_ns, [(token_id, received_ns)], final event)."""
    import httpx

    from bench.load import events

    async with httpx.AsyncClient(base_url=base_url, timeout=DEADLINE_S) as client:
        if (await client.get("/health")).status_code != 200:
            raise RuntimeError("server not healthy")
        payload = {"prompt": prompt, "max_new_tokens": max_new_tokens, "ignore_eos": True}
        tokens, final = [], None
        async with asyncio.timeout(DEADLINE_S):
            send_ns = time.perf_counter_ns()
            async with client.stream("POST", "/generate", json=payload) as response:
                if response.status_code != 200:
                    raise RuntimeError(f"HTTP {response.status_code}")
                async for event, received_ns in events(response):
                    if "done" in event:
                        final = event
                    else:
                        tokens.append((event["token_id"], received_ns))
    if final is None or len(tokens) != max_new_tokens:
        raise RuntimeError(f"stream ended with {len(tokens)} tokens, final {final!r}")
    return send_ns, tokens, final


def pair(arm, base_url, engine):
    """B9.md §2: clear, primer (1 token), then the measured request right after its EOF."""
    engine.clear_prefix_cache()
    hits = engine.stats["prefix_hit_blocks"]
    asyncio.run(stream(base_url, PRIMER, 1))
    primer_hits = engine.stats["prefix_hit_blocks"] - hits
    hits = engine.stats["prefix_hit_blocks"]
    send_ns, tokens, final = asyncio.run(stream(base_url, MEASURED, MEASURED_TOKENS))
    measured_hits = engine.stats["prefix_hit_blocks"] - hits
    want = SHARED_BLOCKS if arm == "on" else 0
    if primer_hits != 0 or measured_hits != want:
        raise RuntimeError(f"{arm}: primer reused {primer_hits} blocks, measured {measured_hits}; "
                           f"B9.md §2 requires 0 and {want}")
    if final.get("prompt_token_ids") not in (None, list(MEASURED_IDS)):
        raise RuntimeError("measured prompt tokenised differently")
    return {"arm": arm, "ttft_ms": (tokens[0][1] - send_ns) / 1e6, "hit_blocks": measured_hits,
            "tokens": [t for t, _ in tokens], "token_ns": [ns - send_ns for _, ns in tokens]}


def serve(engine, codec):
    import uvicorn

    from bellows.server import create_app

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(create_app(engine, codec), log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, name="uvicorn")
    thread.start()
    while not server.started:
        if not thread.is_alive():
            raise RuntimeError("server did not start")
        time.sleep(0.05)
    return f"http://127.0.0.1:{sock.getsockname()[1]}", server, thread, sock


def party_entry(arguments):
    import gc

    import torch

    from bellows.engine import Engine
    from bellows.kv.allocator import KVPool
    from bellows.model import qwen3
    from scripts.b1_gpu import EOS_IDS, Codec

    config = json.loads(Path(arguments[0]).read_text())
    codec = Codec(config["model_dir"])
    if tuple(codec.encode(PRIMER)) != PRIMER_IDS or tuple(codec.encode(MEASURED)) != MEASURED_IDS:
        raise RuntimeError("B9 prompts do not tokenise as registered")
    model = qwen3.load(config["model_dir"], dtype=torch.bfloat16, device="cuda")
    engines, servers = {}, []
    try:
        for arm in ("off", "on"):
            pool = KVPool(model.config, BLOCKS, block_size=BLOCK_SIZE, dtype=model.dtype,
                          device="cuda")
            engine = Engine(model, max_len=MAX_CONTEXT, eos_ids=set(EOS_IDS), kv_pool=pool,
                            prefix_cache=arm == "on")
            engine.start()
            engines[arm] = engine
            servers.append(serve(engine, codec))
        urls = {arm: s[0] for arm, s in zip(("off", "on"), servers)}
        rounds = []
        gc.collect()
        gc.freeze()  # bench/load.py: keep a full collection out of a timed request
        for r in range(WARMUP + N):
            order = ("off", "on") if r % 2 == 0 else ("on", "off")
            results = {arm: pair(arm, urls[arm], engines[arm]) for arm in order}
            rounds.append({"round": r, "warmup": r < WARMUP, "order": order, **results})
            off, on = results["off"]["ttft_ms"], results["on"]["ttft_ms"]
            with open(config["samples"], "a", encoding="utf-8") as out:
                out.write(json.dumps({"warmup": r < WARMUP, "metrics": {
                    "ttft_off_ms": off, "ttft_on_ms": on, "off_over_on": off / on,
                    "off_minus_on_ms": off - on,
                    "outputs_differ": int(results["off"]["tokens"] != results["on"]["tokens"]),
                }}) + "\n")
        Path(config["details"]).write_text(json.dumps({"rounds": rounds}, indent=1))
    finally:
        for _, server, thread, sock in servers:
            server.should_exit = True
            thread.join(30)
            sock.close()
        for engine in engines.values():
            engine.stop()


def run(args):
    from scripts import b1_run_support as support

    samples = Path(os.environ["BELLOWS_SAMPLES"])  # set by scripts/measurement.py
    run_dir = samples.parent
    work = run_dir / "work"
    work.mkdir()
    config = work / "b9.json"
    config.write_text(json.dumps({"model_dir": str(args.model_dir), "samples": str(samples),
                                  "details": str(run_dir / "details.json")}))
    root = Path(__file__).resolve().parents[1]
    evidence = run_dir / "parties" / "B9"
    process = support.launch_party(root, "bench.b9:party_entry", [str(config)], evidence=evidence,
                                   backend="mem_efficient", dtype="bf16", cuda_visible_devices="0")
    support.finish_party(process, evidence, backend="mem_efficient", dtype="bf16")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
