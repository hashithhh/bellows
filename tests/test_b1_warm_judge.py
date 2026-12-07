"""ADR-017 (proposed) warm-stream judge: the decision rule on synthetic judge scores."""

import pytest

from scripts import b1_gpu as gpu
from scripts import b1_warm_judge as wj

EOS = {9}


def judge_with(margins):
    """A judge whose top-1 at step i beats the candidate's token by margins[i] (0 = agrees)."""
    harness = gpu.support_harness()

    def score(prompt_ids, continuation):
        steps = []
        for i, t in enumerate(continuation):
            m = margins.get(i, 0.0)
            top = (t, 10_000) if m == 0 else (10_000, t)
            logits = (5.0, 4.0) if m == 0 else (5.0, 5.0 - m)
            steps.append(harness.Step(t, logits[0] - m if m else logits[0], top, logits, True))
        return steps

    return score


def case(tokens, reason, name="p"):
    return {"name": name, "prompt_ids": [1, 2, 3], "warm": tokens, "reason": reason}


@pytest.fixture(autouse=True)
def short_streams(monkeypatch):
    monkeypatch.setattr(gpu, "NEW_TOKENS", 4)


def test_agreeing_stream_passes():
    out = wj.judge([case([1, 2, 3, 4], "length")], judge_with({}), judge_with({}), 1.9, EOS)
    assert out["summary"]["verdict"] == "pass"


def test_near_tie_below_eps_is_allowed_and_counted():
    out = wj.judge([case([1, 2, 3, 4], "length")], judge_with({2: 0.5}), judge_with({}), 1.9, EOS)
    assert out["summary"]["verdict"] == "pass"
    assert out["summary"]["allowed_near_ties"] == 1
    assert out["summary"]["largest_allowed_margin"] == 0.5


@pytest.mark.parametrize("by", ["r", "o"])
def test_divergence_at_eps_fails(by):
    bad, good = judge_with({1: 1.9}), judge_with({})
    r, o = (bad, good) if by == "r" else (good, bad)
    out = wj.judge([case([1, 2, 3, 4], "length")], r, o, 1.9, EOS)
    assert out["summary"]["failing"] == ["p"]
    assert out["prompts"][0]["failing"] == [f"e_by_{by}"]


def test_stops_at_its_own_first_eos():
    ok = wj.judge([case([1, 9], "eos")], judge_with({}), judge_with({}), 1.9, EOS)
    assert ok["summary"]["verdict"] == "pass"
    for tokens, reason in (([1, 9, 3, 4], "length"), ([1, 9], "length"), ([1, 2, 3], "length")):
        out = wj.judge([case(tokens, reason)], judge_with({}), judge_with({}), 1.9, EOS)
        assert out["summary"]["verdict"] == "fail", (tokens, reason)


def test_malformed_stream_fails():
    out = wj.judge([case(None, None)], judge_with({}), judge_with({}), 1.9, EOS)
    assert out["summary"] == {"verdict": "fail", "failing": ["p"], "o_nonfinite": [],
                              "allowed_near_ties": 0,
                              "largest_allowed_margin": None, "epsilon": 1.9}
