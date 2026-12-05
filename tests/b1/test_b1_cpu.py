"""B1-strict at batch 1 on CPU (step 1.5): the real engine and server, judged by reference.py and
the transformers oracle, on the lively tiny fp32 checkpoint (tests/conftest.py).

This is the CPU half of step 1.5 and the EOS fallback of docs/prereg/B1.md §8(a): EOS is driven
through the real engine-and-server stream, with an EOS id the tiny model is known to emit. It
skips until the owner modules exist. The GPU run (pinned model, gate prompts) uses the
same harness.
"""

import json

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
import harness  # noqa: E402
from fakes import IdCodec  # noqa: E402
from support import TINY_CONFIG, serving  # noqa: E402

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

    # Block size 4 so the lively prompts (up to 33 + 32 tokens) cross many block edges; the
    # pool holds one request at a time with room to spare (Phase 2, docs/prereg/B1.md).
    pool = KVPool(model.config, 32, block_size=4, dtype=model.dtype, device="cpu")
    return {"kv_pool": pool, "prefix_cache": cache == "paged+prefix"}


# Phase 2: B1 at batch 1 must pass through the paged path as well as the Phase 1 cache.
# With the prefix cache (B9 §1), run_b1 sends each prompt twice in a row: the judged
# ignore_eos=true stream first (cold), then the ignore_eos=false stream, which reuses the first
# one's blocks (warm) and must equal it token for token (§8 check).
@pytest.mark.parametrize("cache", ["contiguous", "paged", "paged+prefix"])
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
        serving(engine_mod, server_mod, model, CODEC, max_len=128, eos_ids={eos_id},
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
        )
        readback = harness.precision_settings(environment)
    result["summary"] = harness.summarize(
        result["prompts"], settings={party: readback for party in harness.PARTIES}
    )
    s = result["summary"]
    assert s["verdict"] == "pass", s["failures"] + s["invalid"]
    for c in harness.COMPARISONS:
        assert s["comparisons"][c]["steps"] == len(prompts) * n
    eos_rec = next(rec for rec in result["prompts"] if rec["prompt"] == eos_prompt)["eos"]
    assert eos_rec["ok"] and eos_rec["first_eos_step"] is not None
    assert eos_rec["got_reason"] == "eos"
    assert s["eos_coverage"]["prompts_reaching_eos_under_r"] >= 1
    if cache == "paged+prefix":
        hits = engine.stats["prefix_hits_per_request"]
        assert len(hits) == 2 * len(lively_cases)
        for (prompt, _), warm in zip(lively_cases, hits[1::2]):
            assert warm == (len(prompt) - 1) // 4
    json.dumps(result)
