"""CPU tests of the B1 calibration script (scripts/b1_calibrate.py) on the tiny Qwen3 checkpoint.

The party bodies run in this process (no launcher), on CPU, with fewer tokens and prompts than
the registered attempt. They check the mechanics a GPU attempt depends on: left padding, cached
decoding, the judge, δ, and the record finalize writes.
"""

import json
import math

import harness
import pytest
from support import TOL

from scripts import b1_calibrate as cal
from scripts import b1_run_support as support

pytest.importorskip("torch")
pytest.importorskip("transformers")

# Different lengths, so batches are left-padded; ids inside the tiny vocabulary (512).
PROMPTS = [[5, 17, 300, 42, 9, 77, 120], [8], [400, 3, 3, 250], [61, 62, 63, 64, 65, 66, 67, 68, 69]]
NEW = 6


@pytest.fixture
def config(tiny_checkpoint, tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    config = {"model_dir": str(tiny_checkpoint), "scratch": str(scratch), "device": "cpu",
              "prompt_ids": PROMPTS, "new_tokens": NEW, "runs": 2, "batch_sizes": [1, 2, 4],
              "pad_id": 0}
    path = scratch / "config.json"
    path.write_text(json.dumps(config))
    return path


def test_input_problems_names_each_file(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"not the weights")
    prompts = tmp_path / "calibration.jsonl"
    prompts.write_text("{}\n")
    problems = cal.input_problems(tmp_path, prompts)
    assert any("model.safetensors" in p and "sha256" in p for p in problems)
    assert any("tokenizer.json missing" in p for p in problems)
    assert any("calibration.jsonl" in p for p in problems)


def test_batches_are_consecutive_in_file_order():
    assert cal.batches(16, 4) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]
    assert cal.batches(16, 16) == [list(range(16))]
    assert cal.batches(3, 1) == [[0], [1], [2]]


def test_padded_cached_batches_decode_like_the_oracle(config):
    """Left padding, the mask and position ids must not change any sequence's greedy tokens."""
    import torch

    settings = cal.read_config([config])
    model = cal.load_model(settings, "float32", "sdpa")
    tokens, rows, finite = cal.generate(model, PROMPTS, NEW, keep_rows=True, pad_id=0)
    assert tuple(tokens.shape) == (len(PROMPTS), NEW)
    assert tuple(rows.shape) == (len(PROMPTS), NEW, 512) and bool(finite.all())
    oracle = harness.oracle_last_logits(cal.load_model(settings, "float32", "eager"))
    for p, prompt in enumerate(PROMPTS):
        alone, _, _ = cal.generate(model, [prompt], NEW, keep_rows=False, pad_id=0)
        assert torch.equal(alone[0], tokens[p])
        sequence = list(prompt)
        for i in range(NEW):
            # Every cached, padded row is the no-cache row of the same prefix, not only its argmax.
            expected = oracle(sequence)
            torch.testing.assert_close(rows[p, i], expected, **TOL)
            sequence.append(int(expected.argmax()))
        assert tokens[p].tolist() == sequence[len(prompt):]


def test_delta_uses_the_judge_top1_against_its_next_four():
    step = harness.Step(token=2, token_logit=1.0, top_ids=(2, 0, 4, 1, 3),
                        top_logits=(5.0, 4.0, 3.0, 2.0, 1.0), finite=True)
    row = [3.5, 1.0, 5.5, 0.0, 2.0]  # candidate: C[2] = 5.5
    # judge margins 1, 2, 3, 4; candidate margins 2.0, 3.5, 4.5, 5.5
    assert cal.delta_values([step], [row]) == [1.0, 1.5, 1.5, 1.5]


def test_judge_candidates_records_a_divergence_and_a_nonfinite_row(config):
    import torch

    settings = cal.read_config([config])
    oracle = harness.oracle_last_logits(cal.load_model(settings, "float32", "eager"))
    judge = harness.logits_judge(oracle, top_k=cal.JUDGE_TOP)
    prompt = PROMPTS[0]
    sequence = list(prompt)
    for _ in range(2):
        sequence.append(int(oracle(sequence).argmax()))
    greedy = sequence[len(prompt):]
    second = int(torch.sort(oracle(prompt + greedy[:1]), descending=True, stable=True)[1][1])
    third = int(oracle(prompt + [greedy[0], second]).argmax())  # judged on the candidate's prefix
    wrong = torch.tensor([[greedy[0], second, third]])
    finite = torch.tensor([[True, True, False]])
    found = cal.judge_candidates(judge, [prompt], wrong, finite, None, label="t")
    [divergence] = found["divergences"]
    assert (divergence["prompt"], divergence["step"], divergence["token"]) == (0, 1, second)
    assert divergence["judge_top1"] == greedy[1] and divergence["margin"] > 0
    assert found["nonfinite"] == ["candidate t prompt 0 step 2"]
    assert found["deltas"] == [] and 0 < found["min_judge_margin"] <= divergence["margin"]


def test_parties_produce_a_complete_report(config):
    cal.bf16_candidates([config])
    cal.fp32_premise_and_judge([config])
    scratch = config.parent
    judged = support.read_json(scratch / "judged.json")
    keys = {f"run{r}-b{s}" for r in (1, 2) for s in (1, 2, 4)}
    assert set(judged["delta"]) == set(judged["premise"]) == keys
    for key in keys:
        values = judged["delta"][key]
        assert len(values) == len(PROMPTS) * NEW * 4
        assert all(math.isfinite(x) and x >= 0 for x in values)
        # bf16 against an fp32 judge moves margins: δ = 0 everywhere would mean C was the judge.
        assert max(values) > 0
        # The premise check: fp32 cached and batched candidates agree with O on this fixture.
        assert judged["premise"][key]["divergences"] == []
    assert judged["nonfinite"] == [] and judged["incomplete"] == []
    assert judged["bit_identical"] == {"bf16": True, "premise": True}


def test_finalize_writes_a_valid_record_from_a_complete_attempt(config, tmp_path, monkeypatch):
    cal.bf16_candidates([config])
    cal.fp32_premise_and_judge([config])
    judged = support.read_json(config.parent / "judged.json")
    run_dir = tmp_path / "results" / "b1-cal-test"
    run_dir.mkdir(parents=True)
    support.write_json(run_dir / "summary.json", {"valid": True, "invalid_reasons": []})
    support.write_json(run_dir / "deltas.json", judged["delta"])
    support.write_json(run_dir / "details.json", cal.summarize_judged(judged))
    for name, backend, dtype in (("bf16", "mem_efficient", "bf16"), ("fp32", "math", "fp32")):
        party = cal.parties_dir(run_dir) / name
        party.mkdir(parents=True)
        readback = {**harness.PINNED, "environment": {"CUDA_VISIBLE_DEVICES": "0"},
                    "sdp_enabled": {n: n == backend for n in harness.SDP_BACKENDS},
                    "cudnn_allow_tf32": True, "deterministic_algorithms": False}
        for label in ("start", "end"):
            support.write_json(party / f"{label}.json", readback)
        support.write_json(party / "exit.json", {"returncode": 0, "backend": backend,
                                                 "dtype": dtype, "problems": []})
    # The tiny attempt has 4 prompts, 6 steps, batch sizes 1, 2, 4.
    monkeypatch.setattr(support, "BATCH_SIZES", (1, 2, 4))
    monkeypatch.setattr(harness, "CALIBRATION_N", len(PROMPTS) * NEW * 4 * 3 * 2)
    assert cal.main(["finalize", str(run_dir)]) == 0
    record = support.read_json(run_dir / "calibration.json")
    assert record["valid"] is True, record["invalid"]
    top = max(x for v in judged["delta"].values() for x in v)
    assert record["delta"]["max"] == top
    assert record["epsilon"] == harness.epsilon_from_max(top) > top
    assert record["fp32_divergences"] == 0
    assert record["calibration_details"]["backend_b"] == cal.BACKEND_B


def test_finalize_keeps_an_attempt_with_a_nonfinite_logit_invalid(tmp_path):
    run_dir = tmp_path / "results" / "b1-cal-test"
    run_dir.mkdir(parents=True)
    support.write_json(run_dir / "summary.json", {"valid": True, "invalid_reasons": []})
    support.write_json(run_dir / "deltas.json", {})
    support.write_json(run_dir / "details.json", {"nonfinite": ["judge on bf16 run1-b1 prompt 0 step 3"],
                                                  "incomplete": [], "premise_divergences": []})
    assert cal.main(["finalize", str(run_dir)]) == 1
    record = support.read_json(run_dir / "calibration.json")
    assert record["valid"] is False and record["epsilon"] is None
    assert any("non-finite" in reason for reason in record["invalid"])
