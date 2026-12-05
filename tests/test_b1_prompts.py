"""Guards B1's registered prompt sets (docs/prereg/B1.md §7, D1).

If a hash here changes, the B1 gate was changed after registration. That needs a dated amendment
in B1.md and an ADR, never a silent hash update.
"""

import hashlib
import json
import os
from pathlib import Path

import pytest

PROMPTS = Path(__file__).resolve().parents[1] / "docs" / "prereg" / "b1"
REGISTERED = {
    "gate.jsonl": ("7d7909211e4ce7c4de70ed397e7b1b13c444e15766f109cd0bed71ff002a2621", 39, "gate"),
    "calibration.jsonl": (
        "7cc8d044f1fddc51d53a3e836dc659c6fd7678bd48a840d2703451108305fb3f", 16, "calibration",
    ),
}
TOKENIZER_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
# The pinned tokenizer is not in the repository. Tests that need it skip without it (CI); the
# integrator runs them locally before any registration or calibration commit.
TOKENIZER = Path(os.environ.get(
    "BELLOWS_TOKENIZER", Path.home() / ".cache/bellows-models/qwen3-0.6b-c1899de/tokenizer.json",
))
# Block-boundary prompts added by D1 (block size 16, ADR-011), with their token counts.
BOUNDARY = {"gate-32": 1, "gate-33": 15, "gate-34": 16, "gate-35": 17, "gate-36": 31,
            "gate-37": 32, "gate-38": 33}


def load(name):
    with open(PROMPTS / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_prompt_files_match_registered_hashes():
    for name, (sha, _, _) in REGISTERED.items():
        assert hashlib.sha256((PROMPTS / name).read_bytes()).hexdigest() == sha, name


def test_prompt_counts_and_ids():
    for name, (_, n, prefix) in REGISTERED.items():
        rows = load(name)
        assert [r["id"] for r in rows] == [f"{prefix}-{i:02d}" for i in range(n)], name
        assert all(set(r) == {"id", "prompt"} and r["prompt"] for r in rows), name


def test_gate_and_calibration_do_not_overlap():
    # Calibration sets ε; reusing gate prompts would tune the gate to its own test.
    gate = {r["prompt"] for r in load("gate.jsonl")}
    assert not gate & {r["prompt"] for r in load("calibration.jsonl")}


@pytest.fixture(scope="module")
def encode():
    if not TOKENIZER.is_file():
        pytest.skip(f"pinned tokenizer not at {TOKENIZER}")
    assert hashlib.sha256(TOKENIZER.read_bytes()).hexdigest() == TOKENIZER_SHA256
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    return lambda text: tokenizer.encode(text, add_special_tokens=False).ids


def test_boundary_prompts_have_their_registered_lengths(encode):
    rows = {r["id"]: r["prompt"] for r in load("gate.jsonl")}
    assert {i: len(encode(rows[i])) for i in BOUNDARY} == BOUNDARY


def test_no_calibration_prompt_shares_16_leading_tokens_with_a_gate_prompt(encode):
    gate = [encode(r["prompt"]) for r in load("gate.jsonl")]
    for row in load("calibration.jsonl"):
        ids = encode(row["prompt"])
        for other in gate:
            shared = next((i for i, (a, b) in enumerate(zip(ids, other)) if a != b),
                          min(len(ids), len(other)))
            assert shared < 16, row["id"]
