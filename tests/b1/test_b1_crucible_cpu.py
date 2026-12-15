"""B10's gate on CPU (bench/prereg/B10.md §4): B1-strict through the batch engine and the real
server for the Crucible forward, judged by bellows.reference on the same forward (R) and by
Crucible's own training code (O), on a tiny seeded Crucible (tests/conftest.py).

The CPU half of B10's gate and its EOS fallback, as tests/b1/test_b1_cpu.py is for Qwen3. Also
one pass through Crucible's real BPE codec, so prompts go in as text."""

import json
import types

import pytest
from support import require_module

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("httpx")
pytest.importorskip("uvicorn")
pytest.importorskip("fastapi")
crucible = require_module("bellows.model.crucible")
reference = require_module("bellows.reference")
server_mod = require_module("bellows.server")
batch_mod = require_module("bellows.batch_engine")
import harness  # noqa: E402
from conftest import CRUCIBLE_TINY  # noqa: E402
from fakes import IdCodec  # noqa: E402
from support import TOL, serving  # noqa: E402

from bellows.kv.allocator import KVPool  # noqa: E402
from scripts import b1_batch_coverage as cov  # noqa: E402

CODEC = IdCodec()
STEPS = 32
LENGTHS = (1, 15, 16, 17, 31, 32, 33)   # block edges at block size 4 and 16
VOCAB = CRUCIBLE_TINY["vocab_size"]
BATCH = types.SimpleNamespace(Engine=batch_mod.BatchEngine)


@pytest.fixture(scope="module")
def model(tiny_crucible):
    return crucible.load(tiny_crucible[0], dtype=torch.float32)


@pytest.fixture(scope="module")
def cases(tiny_crucible):
    """[(prompt_ids, Crucible greedy)]: per length, the first seeded prompt whose every greedy
    step has a top-1/top-2 margin of at least 100x the tolerance and >= 4 distinct tokens (as the
    Qwen lively cases: agreement at a near-tie would be luck, not evidence)."""
    last = harness.crucible_last_logits(tiny_crucible[1])
    found = []
    for n in LENGTHS:
        g = torch.Generator().manual_seed(500 + n)
        for _ in range(60):
            prompt = torch.randint(0, VOCAB - 1, (n,), generator=g).tolist()
            cur, out, margin = list(prompt), [], float("inf")
            for _ in range(STEPS):
                row = last(cur)
                top2 = row.topk(2).values
                margin = min(margin, (top2[0] - top2[1]).item())
                out.append(int(row.argmax()))
                cur.append(out[-1])
            if margin >= 100 * TOL["atol"] and len(set(out)) >= 4:
                found.append((prompt, out))
                break
        else:
            pytest.fail(f"no margin-safe prompt of length {n} in 60 draws")
    return found


@pytest.fixture(scope="module")
def eos(cases):
    """(prompt name, EOS id): a token Crucible emits at step >= 4 of a prompt and not before."""
    for prompt, tokens in cases:
        for step in range(4, len(tokens)):
            if tokens[step] not in tokens[:step]:
                return f"crucible-{len(prompt)}", tokens[step]
    pytest.fail("no usable EOS id")


@pytest.mark.parametrize("sending", ["staggered", "all"])
def test_b10_gate_strict_cpu(model, tiny_crucible, cases, eos, sending):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    eos_prompt, eos_id = eos
    prompts = [(f"crucible-{len(p)}", CODEC.decode(p)) for p, _ in cases]
    # Block size 4. A stream holds at most 33 + 31 tokens = 16 blocks: 240 blocks hold all 14
    # streams (no preemption); 20 hold the largest alone but not the batch (must preempt).
    pool = KVPool(model.config, 240 if sending == "staggered" else 20, block_size=4,
                  dtype=torch.float32, device="cpu")
    environment = harness.arithmetic_environment()
    with (
        sdpa_kernel(SDPBackend.MATH),
        serving(BATCH, server_mod, model, CODEC, max_len=CRUCIBLE_TINY["context"],
                eos_ids={eos_id}, kv_pool=pool, trace=True) as (base, engine),
    ):
        run, floors = (("G1", {"min_joins": 10}) if sending == "staggered"
                       else ("G2", {"full_batch": 2}))
        result = harness.run_b1(
            prompts, base_url=base, encode=CODEC.encode, vocab_size=VOCAB, eos_ids={eos_id},
            max_new_tokens=STEPS,
            r_score=harness.reference_judge(reference, model),
            o_score=harness.logits_judge(harness.crucible_last_logits(tiny_crucible[1])),
            r_greedy=lambda ids: reference.greedy(model, ids, STEPS),
            settings=None, timeout=5, deadline=10, sending=sending,
            coverage=lambda sent: cov.check(engine.trace, sent, run, **floors),
        )
        readback = harness.precision_settings(environment)
    result["summary"] = harness.summarize(
        result["prompts"], settings={party: readback for party in harness.PARTIES})
    harness.apply_batch_verdict(result["summary"], result["coverage"])
    s = result["summary"]
    assert s["verdict"] == "pass", s["failures"] + s["invalid"] + s.get("batch_reasons", [])
    for c in harness.COMPARISONS:
        assert s["comparisons"][c]["steps"] == len(prompts) * STEPS
    eos_rec = next(r for r in result["prompts"] if r["prompt"] == eos_prompt)["eos"]
    assert eos_rec["ok"] and eos_rec["got_reason"] == "eos"
    if sending == "staggered":
        assert engine.stats["preemptions"] == 0 and engine.stats["max_batch_seen"] >= 2
    else:
        assert engine.stats["preemptions"] > 0, engine.stats
    assert engine.pool.allocator.num_free == engine.pool.allocator.num_blocks
    json.dumps(result)


def test_text_through_crucibles_codec_matches_crucible(model, tiny_crucible):
    """End to end with the real tokenizer: text in, Crucible's own greedy ids and text out, with
    EOS ending the stream."""
    codec = crucible.Codec(tiny_crucible[0])
    texts = ["Once upon a time", "Lily saw a big red ball. She", "One day, her mom said"]
    last = harness.crucible_last_logits(tiny_crucible[1])
    want = []
    for text in texts:
        cur, out = codec.encode(text), []
        for _ in range(16):
            out.append(int(last(cur).argmax()))
            cur.append(out[-1])
        want.append(out)
    pool = KVPool(model.config, 64, block_size=16, dtype=torch.float32, device="cpu")
    with serving(BATCH, server_mod, model, codec, max_len=CRUCIBLE_TINY["context"],
                 eos_ids={codec.eos_id}, kv_pool=pool) as (base, _):
        got = harness.capture_concurrent(base, [(t, 16, True) for t in texts], "all",
                                         vocab_size=VOCAB, timeout=5, deadline=10)
    for (ids, final), out in zip(got, want):
        assert ids == out and final["reason"] == "length"
