"""B1-strict at batch 1 on CPU (step 1.5): the real engine and server, judged by reference.py and
the transformers oracle, on the lively tiny fp32 checkpoint (tests/conftest.py).

This is the CPU half of step 1.5 and the EOS fallback of docs/prereg/B1.md §8(a): EOS is driven
through the real engine-and-server stream, with an EOS id the tiny model is known to emit. It
skips until the owner modules exist. The GPU run (pinned model, gate prompts) is separate, with the
same harness.
"""

import json
import types

import pytest
from support import require_module

torch = pytest.importorskip("torch")
tf = pytest.importorskip("transformers")
pytest.importorskip("safetensors")
pytest.importorskip("httpx")
pytest.importorskip("uvicorn")
pytest.importorskip("fastapi")
qwen3 = require_module("bellows.model.qwen3")
reference = require_module("bellows.reference")
engine_mod = require_module("bellows.engine")
server_mod = require_module("bellows.server")
batch_mod = require_module("bellows.batch_engine")
import harness  # noqa: E402
from fakes import IdCodec  # noqa: E402
from support import TINY_CONFIG, serving  # noqa: E402

from scripts import b1_batch_coverage as cov  # noqa: E402

CODEC = IdCodec()  # ids written as text, so any id sequence goes through the server unchanged


@pytest.fixture(scope="module")
def model(lively_checkpoint):
    return qwen3.load(lively_checkpoint, dtype=torch.float32)


@pytest.fixture(scope="module")
def oracle_model(lively_checkpoint):
    return tf.Qwen3ForCausalLM.from_pretrained(
        str(lively_checkpoint), dtype=torch.float32, attn_implementation="eager"
    ).eval()


@pytest.fixture(scope="module")
def prompts(lively_cases):
    return [(f"cpu-{len(p)}", CODEC.decode(p)) for p, _ in lively_cases]


@pytest.fixture(scope="module")
def eos(lively_cases):
    """(prompt name, EOS id): a token the oracle emits at step >= 4 of a prompt and not before,
    so with EOS honoured that stream must stop there."""
    for prompt, tokens in lively_cases:
        for step in range(4, len(tokens)):
            if tokens[step] not in tokens[:step]:
                return f"cpu-{len(prompt)}", tokens[step]
    pytest.fail("no usable EOS id in the lively cases")


def engine_kwargs(cache, model):
    if cache == "contiguous":
        return {}
    from bellows.kv.allocator import KVPool

    if cache.startswith("batch"):
        # Phase 3 (docs/prereg/B1-batch.md): the batch engine, block size 4. A stream holds at
        # most 33 + 31 tokens = 16 blocks. Staggered: 240 blocks hold all 14 streams at once, so
        # nothing is preempted. All at once: 20 blocks hold the largest stream alone but not the
        # batch, so it must preempt.
        blocks = 240 if cache == "batch-staggered" else 20
        pool = KVPool(model.config, blocks, block_size=4, dtype=model.dtype, device="cpu")
        return {"kv_pool": pool, "trace": True}

    # Block size 4 so the lively prompts (up to 33 + 32 tokens) cross many block edges; the
    # pool holds one request at a time with room to spare (Phase 2, docs/prereg/B1.md).
    pool = KVPool(model.config, 32, block_size=4, dtype=model.dtype, device="cpu")
    return {"kv_pool": pool, "prefix_cache": cache == "paged+prefix"}


def batch_coverage(cache, engine):
    """B1-batch §4 on this run's trace. 14 requests cannot reach the registered floors (30 joins,
    a 16-row forward), so this CPU check of the machinery, not a gate run, lowers them."""
    if not cache.startswith("batch"):
        return None
    run, floors = (("G1", {"min_joins": 10}) if cache == "batch-staggered"
                   else ("G2", {"full_batch": 2}))
    return lambda sent: cov.check(engine.trace, sent, run, **floors)


def engine_flavour(cache):
    """`serving` builds `module.Engine(...)`: hand it the batch engine under that name."""
    if cache.startswith("batch"):
        return types.SimpleNamespace(Engine=batch_mod.BatchEngine)
    return engine_mod


# Phase 2: B1 at batch 1 must pass through the paged path as well as the Phase 1 cache.
# With the prefix cache (B9 §1), run_b1 sends each prompt twice in a row: the judged
# ignore_eos=true stream first (cold), then the ignore_eos=false stream, which reuses the first
# one's blocks (warm) and must equal it token for token (§8 check).
# Phase 3: the batch engine, with every stream sent concurrently (B1-batch §3: staggered, and all
# at once under a pool small enough to force preemption with recompute).
@pytest.mark.parametrize("cache", ["contiguous", "paged", "paged+prefix", "batch-staggered",
                                   "batch-all"])
def test_b1_strict_cpu(model, oracle_model, prompts, lively_cases, eos, cache):
    n = len(lively_cases[0][1])
    eos_prompt, eos_id = eos
    from torch.nn.attention import SDPBackend, sdpa_kernel

    r_score = harness.reference_judge(reference, model)
    o_score = harness.logits_judge(harness.oracle_last_logits(oracle_model))
    # B1.md §5 (D7): one process holds E (engine thread), R and O here, and the SDPA flags are
    # process-wide, so one `math`-only setting and one read-back after the run cover all three.
    # The environment record is taken here, after pytest imported torch; a counted run takes it
    # in its entry point before `import torch` (D7 item 1(a)).
    environment = harness.arithmetic_environment()
    with (
        sdpa_kernel(SDPBackend.MATH),
        serving(engine_flavour(cache), server_mod, model, CODEC, max_len=128, eos_ids={eos_id},
                **engine_kwargs(cache, model)) as (base, engine),
    ):
        result = harness.run_b1(
            prompts,
            base_url=base,
            encode=CODEC.encode,
            vocab_size=TINY_CONFIG["vocab_size"],
            eos_ids={eos_id},
            max_new_tokens=n,
            r_score=r_score,
            o_score=o_score,
            r_greedy=lambda ids: reference.greedy(model, ids, n),
            settings=None,  # read back after the run, below
            timeout=5,  # per read; with the deadline, 7 prompts x 2 streams stay under the
            deadline=10,  # mutant runner's 300 s even if every stream hangs or runs on
            sending=cache[len("batch-"):] if cache.startswith("batch") else "sequential",
            coverage=batch_coverage(cache, engine),
        )
        readback = harness.precision_settings(environment)
    result["summary"] = harness.summarize(
        result["prompts"], settings={party: readback for party in harness.PARTIES}
    )
    if cache.startswith("batch"):
        harness.apply_batch_verdict(result["summary"], result["coverage"])
    s = result["summary"]
    assert s["verdict"] == "pass", s["failures"] + s["invalid"] + s.get("batch_reasons", [])
    for c in harness.COMPARISONS:
        assert s["comparisons"][c]["steps"] == len(prompts) * n
    eos_rec = next(rec for rec in result["prompts"] if rec["prompt"] == eos_prompt)["eos"]
    assert eos_rec["ok"] and eos_rec["first_eos_step"] is not None
    assert eos_rec["got_reason"] == "eos"
    assert s["eos_coverage"]["prompts_reaching_eos_under_r"] >= 1
    if cache == "batch-staggered":
        assert engine.stats["preemptions"] == 0
        assert engine.stats["max_batch_seen"] >= 2
    if cache == "batch-all":
        assert engine.stats["preemptions"] > 0, engine.stats
    if cache.startswith("batch"):
        assert engine.pool.allocator.num_free == engine.pool.allocator.num_blocks
    if cache == "paged+prefix":
        hits = engine.stats["prefix_hits_per_request"]
        assert len(hits) == 2 * len(lively_cases)
        for (prompt, _), warm in zip(lively_cases, hits[1::2]):
            assert warm == (len(prompt) - 1) // 4
    json.dumps(result)


@pytest.mark.parametrize("sending", ["staggered", "all"])
def test_batch_eos_on_the_last_allowed_token_through_the_server(model, lively_cases, eos,
                                                                sending):
    """B1-batch §6 EOS fallback, at the length boundary: through /generate and the batch engine,
    a stream whose first EOS is its last allowed token stops with reason `eos`, not `length`;
    one token shorter, it stops with `length` before reaching EOS."""
    eos_prompt, eos_id = eos
    prompt, out = next((p, o) for p, o in lively_cases if f"cpu-{len(p)}" == eos_prompt)
    k = out.index(eos_id)
    text = CODEC.decode(prompt)
    with serving(engine_flavour("batch-all"), server_mod, model, CODEC, max_len=128,
                 eos_ids={eos_id}, **engine_kwargs("batch-staggered", model)) as (base, _):
        got = harness.capture_concurrent(base, [(text, k + 1, False), (text, k, False)], sending,
                                         vocab_size=TINY_CONFIG["vocab_size"], timeout=5,
                                         deadline=10)
    (at_limit, final_at), (short, final_short) = got
    assert at_limit == out[:k + 1] and final_at["reason"] == "eos"
    assert short == out[:k] and final_short["reason"] == "length"
