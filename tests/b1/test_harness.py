"""Self-tests of the B1 harness (tests/b1/harness.py) with synthetic judges.

They need no owner module, so they run before any engine exists. Each one pins a rule of
docs/prereg/B1.md to a case the harness must get right, including the counterexample from the
review of the B1 draft.
"""

import base64
import hashlib
import json
import math
import os
import random
import subprocess
import threading
import time
from contextlib import contextmanager
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import harness
import pytest

V = 8  # vocabulary of the synthetic judges


def readback(sdp="math", **changes):
    """A party's arithmetic-policy read-back (B1.md §5, D7) with one SDPA backend enabled, and
    an empty environment record (no TORCH_/CUBLAS/... variable at launch)."""
    s = dict(harness.PINNED)
    s["sdp_enabled"] = {name: name == sdp for name in harness.SDP_BACKENDS}
    s["cudnn_allow_tf32"] = True
    s["deterministic_algorithms"] = False
    s["environment"] = {}
    return s | changes


def without(settings, key):
    return {k: v for k, v in settings.items() if k != key}


FP32 = {party: readback() for party in harness.PARTIES}  # strict tier: math everywhere

CALIBRATION_N = 16 * 128 * 4 * 3 * 2  # B1.md §6 item 10: 49,152 δ values in one attempt
EPS = 0.096  # B1.md §6 item 4: max δ 0.0951 rounded strictly up to 2 significant figures


def calibration(epsilon=EPS, max_delta=0.0951, **changes):
    """A loaded calibration result (B1.md §6 item 11) for a valid attempt, `changes` applied to
    the record. "bf16" is the process that ran the bf16 candidates; every other process is fp32."""
    record = {
        "valid": True,
        "invalid": [],
        "delta": {"n": CALIBRATION_N, "max": max_delta},
        "epsilon": epsilon,
        "settings": {"bf16": readback("mem_efficient"), "fp32": readback()},
    }
    return {
        "file": "results/b1-calibration.json",
        "commit": "c0" * 20,
        "blob": "b1" * 20,
        "sha256": "ab" * 32,
        "record": record | changes,
    }


BF16 = FP32 | {"E": readback("mem_efficient")}


def table_judge(table, default=0):
    """A judge whose logits depend on the prefix: table[tuple(prefix)] -> logits (else `default`
    wins by 1.0). Records every prefix it is asked about."""
    seen = []

    def last_logits(prefix):
        seen.append(tuple(prefix))
        if tuple(prefix) in table:
            return list(table[tuple(prefix)])
        logits = [0.0] * V
        logits[default] = 1.0
        return logits

    judge = harness.logits_judge(last_logits)
    judge.seen = seen
    return judge


def onehot(token, value=1.0):
    logits = [0.0] * V
    logits[token] = value
    return logits


def test_matching_candidate_passes():
    judge = table_judge({(5,): onehot(3), (5, 3): onehot(4), (5, 3, 4): onehot(1)})
    r = harness.compare(judge([5], [3, 4, 1]))
    assert r["steps"] == 3 and r["divergences"] == [] and r["nonfinite_steps"] == []


def test_divergence_reports_step_token_and_margin():
    judge = table_judge({(5,): onehot(3), (5, 3): [0.0, 0.0, 0.25, 0.0, 2.0, 0, 0, 0]})
    r = harness.compare(judge([5], [3, 2]))
    (d,) = r["divergences"]
    assert (d["step"], d["token"], d["judge_top1"], d["margin"]) == (1, 2, 4, 1.75)
    assert d["judge_top"][0] == [4, 2.0]


def test_judge_scores_the_candidates_prefix():
    # After the candidate leaves the judge's path at step 0, steps 1 and 2 must still be judged,
    # on the candidate's own prefix (B1.md §4), not on the judge's.
    judge = table_judge({(5,): onehot(3)}, default=6)
    judge([5], [2, 6, 6])
    assert judge.seen == [(5,), (5, 2), (5, 2, 6)]


def test_ties_go_to_the_lowest_id():
    tie = [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0]  # ids 3 and 5 tie
    judge = table_judge({(5,): tie})
    assert harness.compare(judge([5], [3]))["divergences"] == []
    (d,) = harness.compare(judge([5], [5]))["divergences"]
    assert (d["judge_top1"], d["margin"]) == (3, 0.0)  # strict tier: a tie is a divergence
    zero = harness.compare(judge([5], [5]), eps=0.0)  # ε = 0 is token identity (B1.md §5)
    assert len(zero["divergences"]) == 1 and zero["allowed_near_ties"] == []


def test_bf16_allows_only_margins_below_eps():
    # ADR-008: margin < ε. The case at exactly ε fails; ε is rounded strictly above the
    # calibrated maximum (B1.md §6) so the calibration case itself is still allowed.
    logits = [0.0, 0.0, 0.0, 1.0, 0.75, 0.0, 0.0, 0.0]  # margin 0.25
    judge = table_judge({(5,): logits})
    below = harness.compare(judge([5], [4]), eps=0.26)
    assert below["divergences"] == [] and len(below["allowed_near_ties"]) == 1
    at = harness.compare(judge([5], [4]), eps=0.25)
    assert len(at["divergences"]) == 1 and at["allowed_near_ties"] == []
    assert below["allowance_covered_steps"] == 1 and at["allowance_covered_steps"] == 0


def test_review_counterexample_needs_e_judged_by_o():
    # From the review of the B1 draft (6140f5f, finding 1). R and E share a forward-pass bug
    # that shows only at prefix [0, 1]. E takes an allowed near-tie at step 0 (margin 0.01 <=
    # ε 0.02), reaching that prefix. R judged by O never sees [0, 1]; E judged by R agrees with
    # the bug; only E judged by O catches it.
    near_tie = [0.01, 0.0] + [-9.0] * (V - 2)
    oracle = table_judge({(0,): near_tie, (0, 0): onehot(0), (0, 1): onehot(0)})
    reference = table_judge({(0,): near_tie, (0, 0): onehot(0), (0, 1): onehot(1)})  # the bug
    e_tokens, r_tokens = [1, 1], [0, 0]
    eps = 0.02  # a calibrated max δ of 0.0195 rounds strictly up to 0.020
    records = [
        {
            "prompt": "p",
            "stream_problems": [],
            "eos": {"ok": True},
            "e_by_r": harness.compare(reference([0], e_tokens), eps, e_tokens),
            "e_by_o": harness.compare(oracle([0], e_tokens), eps, e_tokens),
            "r_by_o": harness.compare(oracle([0], r_tokens), None, r_tokens),
        }
    ]
    cal = calibration(epsilon=eps, max_delta=0.0195)
    s = harness.summarize(records, eps, BF16, calibration=cal)
    assert s["verdict"] == "fail", s["invalid"]
    assert s["comparisons"]["e_by_r"]["divergent_steps"] == 0
    assert s["comparisons"]["r_by_o"]["divergent_steps"] == 0
    assert s["comparisons"]["e_by_o"]["divergent_steps"] == 1


def final_event(n, **changes):
    """A final event that keeps to docs/specs/server.md, with `changes` applied."""
    timing = {"t_submit": 0.0, "t_first_token": None, "t_done": 0.5}
    event = {
        "done": True,
        "reason": "length",
        "num_tokens": n,
        "text": "",
        "prompt_token_ids": [0],
        "error": None,
        "timing": timing,
    }
    return event | changes


def events(*tokens, final=None):
    lines = [f'data: {{"token_id": {t}, "text": ""}}' for t in tokens]
    end = final_event(len(tokens), **(final or {}))
    return [x for line in lines for x in (line, "")] + [f"data: {json.dumps(end)}", ""]


def token_line(body):
    return [f"data: {body}", ""]


def test_read_events_accepts_the_contract():
    ids, final = harness.read_events(events(3, 4, 7), vocab_size=V)
    assert ids == [3, 4, 7] and final["reason"] == "length"


ONE = {"num_tokens": 1}
TIMING = final_event(0)["timing"]
OVERFLOW = ["data: " + json.dumps(final_event(0)).replace('"t_done": 0.5', '"t_done": 1e400'), ""]
NO_TIMING = {k: v for k, v in final_event(1).items() if k != "timing"}


@pytest.mark.parametrize(
    "lines,reason",
    [
        (events(3, 8), "not an integer in"),  # id == vocab size
        (events(3, -1), "not an integer in"),
        ([*token_line('{"token_id": true, "text": ""}'), *events(final=ONE)], "not an integer"),
        ([*token_line('{"token_id": 2.0, "text": ""}'), *events(final=ONE)], "not an integer"),
        ([*token_line('{"token_id": "2", "text": ""}'), *events(final=ONE)], "not an integer"),
        (events(3, 4)[:-2], "without a final event"),
        ([*events(3), 'data: {"token_id": 4, "text": ""}'], "after the final event"),
        (["data: not json", *events()], "not JSON"),
        (["event: token", *events(3)], "not a data event"),
        (events(3, 4, final={"num_tokens": 3}), "num_tokens 3 but 2"),
        # Review pass 2, finding 4: framing, exact fields, booleans.
        (['data: {"token_id": 3, "text": ""}', *events(3, final=ONE)], "without a blank line"),
        (events(3)[:-1], "ended inside an event"),
        ([*token_line('{"token_id": 3}'), *events(final=ONE)], "token event keys"),
        ([*token_line('{"token_id": 3, "text": "", "x": 1}'), *events(final=ONE)], "token event"),
        ([*token_line('{"token_id": 3, "text": 7}'), *events(final=ONE)], "token event"),
        (events(3, final={"num_tokens": True}), "num_tokens is not an integer"),
        (events(3, final={"prompt_token_ids": [True]}), "prompt_token_ids"),
        (events(3, final={"prompt_token_ids": "0"}), "prompt_token_ids"),
        (["data: " + json.dumps(NO_TIMING), ""], "final event keys"),
        (events(3, final={"reason": "stop"}), "reason"),
        (events(3, final={"done": "yes"}), "done"),
        (events(3, final={"error": 5}), "error"),
        (events(3, final={"timing": {"t_submit": 0.0}}), "timing"),
        (events(3, final={"timing": {"t_submit": "0", "t_first_token": 1, "t_done": 2}}), "timing"),
        # Review pass 3, finding 4: an unhashable reason raised TypeError, not Malformed.
        (events(3, final={"reason": []}), "reason"),
        (events(3, final={"reason": {}}), "reason"),
        (events(3, final={"reason": 5}), "reason"),
        # Review pass 4, finding 3: Python's decoder accepts NaN and Infinity, which are not JSON.
        (events(3, final={"timing": TIMING | {"t_submit": math.nan}}), "not JSON"),
        (events(3, final={"timing": TIMING | {"t_first_token": -math.inf}}), "not JSON"),
        ([*token_line('{"token_id": 3, "text": "", "x": Infinity}'), *events(final=ONE)], "not JSON"),
        (OVERFLOW, "timing"),  # 1e400 is valid JSON and decodes to inf
        (["data: " + "[" * 100_000, ""], "not JSON"),  # RecursionError, not ValueError
    ],
    ids=[
        "id==vocab",
        "negative",
        "bool",
        "float",
        "string",
        "no-final",
        "after-final",
        "not-json",
        "non-data-line",
        "num-tokens",
        "unframed",
        "unterminated-final",
        "token-missing-text",
        "token-extra-key",
        "token-text-not-str",
        "final-bool-count",
        "final-bool-prompt-id",
        "final-prompt-ids-not-list",
        "final-missing-field",
        "final-bad-reason",
        "final-done-not-true",
        "final-bad-error",
        "final-timing-keys",
        "final-timing-type",
        "final-reason-list",
        "final-reason-object",
        "final-reason-int",
        "final-timing-nan",
        "final-timing-neg-infinity",
        "token-infinity",
        "final-timing-overflow",
        "deep-nesting",
    ],
)
def test_read_events_rejects_malformed_streams(lines, reason):
    with pytest.raises(harness.Malformed) as caught:
        harness.read_events(lines, vocab_size=V)
    assert reason in caught.value.reason  # failed for the reason under test, not another
    assert caught.value.raw  # the raw lines are kept for the record


def test_read_events_ignores_comments_and_extra_blank_lines():
    lines = [": keep-alive", "", 'data: {"token_id": 3, "text": ""}', ": ping", "", ""]
    lines += ["data: " + json.dumps(final_event(1)), ""]
    assert harness.read_events(lines, vocab_size=V)[0] == [3]


def test_read_events_stops_a_runaway_stream_at_max_tokens():
    def endless():  # bounded, so a parser without the check fails instead of hanging
        for _ in range(1000):
            yield 'data: {"token_id": 1, "text": ""}'
            yield ""

    with pytest.raises(harness.Malformed) as caught:
        harness.read_events(endless(), vocab_size=V, max_tokens=4)
    assert "more than max_new_tokens=4" in caught.value.reason


@pytest.mark.parametrize(
    "stopped,reason,ok",
    [
        ([1, 2, 7], "eos", True),
        ([1, 2, 7, 3], "eos", False),  # one token late
        ([1, 2], "eos", False),  # one token early
        ([1, 2, 7], "length", False),  # wrong reason
    ],
)
def test_check_eos(stopped, reason, ok):
    assert harness.check_eos([1, 2, 7, 3, 7], stopped, reason, {7})["ok"] is ok


def test_check_eos_without_eos_wants_the_full_stream():
    assert harness.check_eos([1, 2, 3], [1, 2, 3], "length", {7})["ok"]
    assert not harness.check_eos([1, 2, 3], [1, 2], "length", {7})["ok"]


def clean_record(prompt="p", steps=3, eps=None):
    """A passing record; `eps` is the tier E was compared in (R by O is always strict)."""
    judge = table_judge({}, default=1)
    good = harness.compare(judge([0], [1] * steps), eps, [1] * steps)
    return {
        "prompt": prompt,
        "stream_problems": [],
        "r_problems": [],
        "eos": {"ok": True},
        "r_reached_eos": False,
        "e_by_r": good,
        "e_by_o": good,
        "r_by_o": harness.compare(judge([0], [1] * steps), None, [1] * steps),
    }


def nonfinite(comparison):
    rec = clean_record(steps=1)
    nan = harness.Step(1, float("nan"), (1,), (float("nan"),), False)
    rec[comparison] = harness.compare([nan], None, [1])
    return rec


def incomplete(comparison, how):
    rec = clean_record()
    steps = table_judge({}, default=1)([0], [1, 1, 1])
    if how == "short":
        rec[comparison] = harness.compare(steps[:2], None, [1, 1, 1])
    elif how == "other-tokens":
        rec[comparison] = harness.compare(steps, None, [1, 2, 1])
    else:  # no expected list given
        rec[comparison] = harness.compare(steps)
    return rec


@pytest.mark.parametrize(
    "rec,verdict",
    [
        (clean_record(), "pass"),
        ({"prompt": "p", "malformed": {"reason": "x", "raw": []}}, "fail"),
        (clean_record() | {"stream_problems": ["127 tokens"]}, "fail"),
        (clean_record() | {"eos": {"ok": False}}, "fail"),
        (nonfinite("e_by_r"), "fail"),  # R is Bellows' own model code
        (nonfinite("e_by_o"), "invalid"),  # the oracle is broken
        (nonfinite("r_by_o"), "invalid"),
        # Review pass 2, finding 1: a judge that scores fewer steps, or other tokens, than the
        # candidate has must not pass with fewer steps to fail.
        (incomplete("e_by_r", "short"), "fail"),  # R is Bellows' code
        (incomplete("e_by_r", "other-tokens"), "fail"),
        (incomplete("e_by_o", "short"), "invalid"),  # O is the oracle
        (incomplete("r_by_o", "short"), "invalid"),
        (incomplete("e_by_o", "unchecked"), "invalid"),
        (clean_record() | {"r_problems": ["R's own continuation has 2 tokens"]}, "fail"),
        # Review pass 3, finding 3: R's ids are malformed, so R by O is not scored; that may
        # only happen when R's problem already fails the prompt.
        (clean_record() | {"r_problems": ["R's token 0 is True"], "r_by_o": None}, "fail"),
        (clean_record() | {"r_by_o": None}, "invalid"),
    ],
    ids=[
        "clean",
        "malformed",
        "length",
        "eos",
        "R-nonfinite",
        "O-nonfinite-E",
        "O-nonfinite-R",
        "R-short-scores",
        "R-scored-other-tokens",
        "O-short-scores-E",
        "O-short-scores-R",
        "completeness-unchecked",
        "R-short-continuation",
        "R-bad-ids-not-scored",
        "comparison-missing",
    ],
)
def test_summary_verdicts(rec, verdict):
    s = harness.summarize([rec], settings=FP32)
    assert s["verdict"] == verdict, s
    json.dumps(s)


def test_an_empty_gate_is_invalid():
    s = harness.summarize([], settings=FP32)
    assert s["verdict"] == "invalid" and "no prompts were judged" in s["invalid"]


def test_compare_reports_incomplete_scoring():
    steps = table_judge({}, default=1)([0], [1, 1, 1])
    assert harness.compare(steps, None, [1, 1, 1])["incomplete"] is None
    assert "2 scored steps for 3" in harness.compare(steps[:2], None, [1, 1, 1])["incomplete"]
    assert "steps [1]" in harness.compare(steps, None, [1, 2, 1])["incomplete"]


@pytest.mark.parametrize("eps", [math.inf, -0.01, math.nan, True, "0.1"])
def test_epsilon_must_be_finite_and_not_negative(eps):
    # Review pass 2, finding 3: an infinite ε admitted a clear-margin divergence.
    steps = table_judge({(0,): onehot(3, 9.0)})([0], [4])  # margin 9 against the candidate
    with pytest.raises(ValueError):
        harness.compare(steps, eps, [4])
    with pytest.raises(ValueError):
        harness.summarize([clean_record()], eps, FP32)
    with pytest.raises(ValueError):
        harness.run_b1(
            [("p", "x")],
            base_url="http://127.0.0.1:9",  # never contacted: ε is checked first
            encode=lambda text: [0],
            vocab_size=V,
            eos_ids={7},
            max_new_tokens=1,
            r_score=None,
            o_score=None,
            r_greedy=None,
            eps=eps,
        )


@pytest.mark.parametrize(
    "settings",
    [
        None,
        {"E": readback(), "R": readback()},  # no read-back from O
        FP32 | {"E": readback(allow_tf32=True)},
        FP32 | {"R": readback(fp32_precision="tf32")},
        FP32 | {"O": readback(float32_matmul_precision="high")},
        FP32 | {"E": readback(allow_bf16_reduced_precision_reduction=False)},
        FP32 | {"E": readback(fp16_bf16_reduction_math_sdp=True)},
        FP32 | {"E": readback(allow_tf32=0)},  # equal to False, but not a bool
        FP32 | {"R": {k: v for k, v in readback().items() if k != "allow_tf32"}},
        FP32 | {"E": readback() | {"sdp_enabled": {"math": True}}},  # backends not all named
        FP32 | {"E": readback() | {"sdp_enabled": {n: True for n in harness.SDP_BACKENDS}}},
        FP32 | {"E": readback("mem_efficient")},  # strict tier: E is fp32, so math only
        FP32 | {"O": readback("flash")},
        # Review pass 3, finding 1: the recorded-only fields are evidence too.
        FP32 | {"E": without(readback(), "cudnn_allow_tf32")},
        FP32 | {"O": without(readback(), "deterministic_algorithms")},
        FP32 | {"R": readback(cudnn_allow_tf32=1)},
        # Review pass 3 on cc/1.0, finding 1: the environment at launch (B1.md §5, D7).
        FP32 | {"E": without(readback(), "environment")},
        FP32 | {"E": readback(environment=[])},
        FP32 | {"E": readback(environment={"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1"})},
        FP32 | {"R": readback(environment={"NVIDIA_TF32_OVERRIDE": "0"})},
        FP32 | {"O": readback(environment={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"})},
        FP32 | {"E": readback(environment={"PYTORCH_ALLOC_CONF": "expandable_segments:True"})},
        FP32 | {"E": readback(environment={"CUDA_LAUNCH_BLOCKING": "1"})},
        FP32 | {"E": readback(environment={"TORCH_CUDNN_V8_API_DISABLED": "1"})},
    ],
    ids=[
        "no-evidence",
        "party-missing",
        "tf32-allowed",
        "fp32-precision-tf32",
        "matmul-precision-high",
        "bf16-reduction-off",
        "math-sdp-reduction-on",
        "int-for-bool",
        "key-missing",
        "backends-unnamed",
        "all-backends-on",
        "fp32-not-math",
        "oracle-not-math",
        "cudnn-tf32-missing",
        "deterministic-missing",
        "cudnn-tf32-int",
        "environment-missing",
        "environment-not-a-record",
        "tf32-cublas-override",
        "nvidia-tf32-override",
        "cublas-workspace",
        "pytorch-alloc-conf",
        "cuda-launch-blocking",
        "cudnn-v8-disabled",
    ],
)
def test_arithmetic_policy_evidence_is_required(settings):
    # Review pass 2, finding 3: no evidence, or evidence off the pinned policy, cannot pass.
    assert harness.summarize([clean_record()], settings=FP32)["verdict"] == "pass"
    s = harness.summarize([clean_record()], settings=settings)
    assert s["verdict"] == "invalid" and s["invalid"], s


def test_cuda_visible_devices_is_the_one_allowed_variable():
    visible = {p: readback(environment={"CUDA_VISIBLE_DEVICES": "0"}) for p in harness.PARTIES}
    assert harness.summarize([clean_record()], settings=visible)["verdict"] == "pass"


def test_arithmetic_environment_records_only_the_pinned_prefixes():
    environ = {
        "PATH": "/usr/bin",
        "HF_HOME": "/hf",
        "TORCHINDUCTOR_CACHE_DIR": "/tmp/x",  # not TORCH_: inductor is not used
        "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1",
        "PYTORCH_ALLOC_CONF": "x",
        "CUDA_VISIBLE_DEVICES": "0",
        "CUBLASLT_WORKSPACE_SIZE": "1024",
        "CUDNN_ERRATA_JSON_FILE": "/e.json",
        "NVIDIA_TF32_OVERRIDE": "0",
    }
    assert harness.arithmetic_environment(environ) == {
        k: v for k, v in environ.items() if k not in ("PATH", "HF_HOME", "TORCHINDUCTOR_CACHE_DIR")
    }


TWO_BACKENDS = readback() | {
    "sdp_enabled": {n: n in ("flash", "mem_efficient") for n in harness.SDP_BACKENDS}
}


def test_review_probe_a_free_standing_epsilon_cannot_pass():
    # Review pass 3, finding 1: both judges put token 0 ten above E's token 1. ε = 11 with a
    # matching settings dictionary passed, with one allowed divergence.
    steps = table_judge({(0,): onehot(0, 10.0)})([0], [1])
    rec = clean_record(steps=1, eps=11) | {
        "e_by_r": harness.compare(steps, 11, [1]),
        "e_by_o": harness.compare(steps, 11, [1]),
    }
    s = harness.summarize([rec], 11, BF16, calibration=readback("mem_efficient"))
    assert s["verdict"] == "invalid", s  # a read-back is not a calibration record
    s = harness.summarize([rec], 11, BF16, calibration=calibration())  # the record says 0.096
    assert s["verdict"] == "invalid" and any("0.096" in x for x in s["invalid"]), s


@pytest.mark.parametrize(
    "cal,eps",
    [
        (None, EPS),
        (calibration(valid=False), EPS),
        (calibration(valid="true"), EPS),
        (calibration(invalid=["run 2: out of memory at batch 16"]), EPS),
        (calibration(delta={"n": CALIBRATION_N - 1, "max": 0.0951}), EPS),
        (calibration(delta={"n": CALIBRATION_N, "max": math.nan}), EPS),
        (calibration(delta={"n": CALIBRATION_N, "max": -0.0951}), EPS),
        (calibration(delta={"n": CALIBRATION_N}), EPS),
        (calibration(epsilon=0.1), 0.1),  # agrees with the run, not with the rounding rule
        (calibration(), 0.1),  # the run's ε is not the record's
        (calibration(settings={"bf16": readback("mem_efficient")}), EPS),  # no fp32 process
        (calibration(settings={"fp32": readback()}), EPS),  # no bf16 process
        (calibration(settings={"bf16": TWO_BACKENDS, "fp32": readback()}), EPS),
        (calibration(settings={"bf16": readback("mem_efficient"), "o": readback("flash")}), EPS),
        (calibration(settings={"bf16": readback("flash"), "fp32": readback()}), EPS),  # E differs
        (
            calibration(
                settings={
                    "bf16": readback("mem_efficient", environment={"NVIDIA_TF32_OVERRIDE": "0"}),
                    "fp32": readback(),
                }
            ),
            EPS,
        ),
        (
            calibration(
                settings={
                    "bf16": without(readback("mem_efficient"), "deterministic_algorithms"),
                    "fp32": readback(),
                }
            ),
            EPS,
        ),
        (calibration() | {"sha256": None}, EPS),
        (calibration() | {"sha256": "not-a-digest"}, EPS),
        (calibration()["record"], EPS),  # the record without its file and sha256
        # Review pass 4, finding 1: only an envelope bound to a commit and blob can supply ε.
        ({k: v for k, v in calibration().items() if k != "commit"}, EPS),
        ({k: v for k, v in calibration().items() if k != "blob"}, EPS),
        (calibration() | {"commit": "c0ffee"}, EPS),  # not a full sha
        (calibration() | {"blob": None}, EPS),
    ],
    ids=[
        "none",
        "attempt-invalid",
        "valid-not-bool",
        "invalid-reasons",
        "delta-count",
        "delta-max-nan",
        "delta-max-negative",
        "delta-max-missing",
        "eps-not-the-rounding",
        "eps-not-the-records",
        "no-fp32-process",
        "no-bf16-process",
        "bf16-two-backends",
        "fp32-process-not-math",
        "e-differs-from-bf16-process",
        "bf16-process-environment",
        "bf16-process-recorded-only-missing",
        "sha256-missing",
        "sha256-malformed",
        "not-loaded",
        "no-commit",
        "no-blob",
        "short-commit",
        "blob-not-a-sha",
    ],
)
def test_bf16_tier_needs_a_valid_calibration_record(cal, eps):
    rec = clean_record(eps=eps)
    ok = harness.summarize([clean_record(eps=EPS)], EPS, BF16, calibration=calibration())
    assert ok["verdict"] == "pass", ok["invalid"]
    s = harness.summarize([rec], eps, BF16, calibration=cal)
    assert s["verdict"] == "invalid" and s["invalid"], s


def test_bf16_party_rules_still_hold_with_a_valid_record():
    rec = clean_record(eps=EPS)
    two = calibration(settings={"bf16": TWO_BACKENDS, "fp32": readback()})
    s = harness.summarize([rec], EPS, FP32 | {"E": TWO_BACKENDS}, calibration=two)
    assert s["verdict"] == "invalid" and any("exactly one" in x for x in s["invalid"])
    s = harness.summarize([rec], EPS, BF16 | {"R": readback("mem_efficient")}, calibration())
    assert s["verdict"] == "invalid"  # R is fp32 in every tier


@pytest.mark.parametrize(
    "max_delta,eps",
    [
        (0.25, 0.26),  # already 2 s.f.: one step up, so the calibration case stays < ε
        (0.2512, 0.26),
        (0.0951, 0.096),
        (0.0195, 0.02),
        (9.95, 10.0),  # the double 9.95 is just below 9.95
        (1.0, 1.1),
        (123.0, 130.0),
        (0.0, 0.0),  # max δ = 0 gives ε = 0: token identity
        # Review pass 4, finding 2: the next 2 s.f. value, as a float, can equal max δ itself.
        (0.3, 0.31),
        (0.09, 0.091),
        (0.24, 0.25),
        (0.7, 0.71),
        (1.2, 1.3),
        (0.99, 1.0),  # across a decade: 0.99 is taken, so 1.0
    ],
)
def test_epsilon_from_max_rounds_strictly_up(max_delta, eps):
    assert harness.epsilon_from_max(max_delta) == eps
    assert max_delta < eps or max_delta == eps == 0.0


def test_the_summary_keeps_the_evidence():
    s = harness.summarize([clean_record(eps=EPS)], EPS, BF16, calibration=calibration())
    assert s["verdict"] == "pass", s["invalid"]
    assert s["settings"]["E"]["deterministic_algorithms"] is False
    assert s["settings"]["E"]["environment"] == {}
    kept = s["calibration"]
    assert kept["sha256"] == "ab" * 32 and kept["file"] == "results/b1-calibration.json"
    assert kept["commit"] == "c0" * 20 and kept["blob"] == "b1" * 20
    assert kept["epsilon"] == EPS and kept["delta"] == {"n": CALIBRATION_N, "max": 0.0951}
    assert kept["settings"]["bf16"]["sdp_enabled"]["mem_efficient"] is True
    json.dumps(s)


def previous_candidate(eps):
    """The 2-significant-figure value just below `eps` (itself one), as a Decimal."""
    d = Decimal(repr(eps))
    unit = Decimal(1).scaleb(d.adjusted() - 1)
    steps = d / unit  # 10 to 99
    return (steps - 1) * unit if steps > 10 else 99 * unit / 10


def test_epsilon_is_the_smallest_2sf_float_strictly_above_the_max():
    # B1.md §6 item 4: the calibration case itself must satisfy m_i < ε, in floats.
    rng = random.Random(0)
    maxima = [k / 1000 for k in range(1, 3000)] + [k / 100 for k in range(1, 1000)]
    maxima += [rng.uniform(1e-6, 1e3) for _ in range(3000)]
    for x in maxima:
        eps = harness.epsilon_from_max(x)
        assert eps > x, x
        assert len(Decimal(repr(eps)).normalize().as_tuple().digits) <= 2, (x, eps)
        assert float(previous_candidate(eps)) <= x, (x, eps)


GIT_TEST_ENV = {
    "PATH": os.defpath,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_AUTHOR_NAME": "Fixture",
    "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
    "GIT_COMMITTER_NAME": "Fixture",
    "GIT_COMMITTER_EMAIL": "fixture@example.invalid",
}
RESULT = "results/b1-calibration.json"


def git(repo, *args):
    run = subprocess.run(["git", *args], cwd=repo, env=GIT_TEST_ENV, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    return run.stdout.strip()


@pytest.fixture
def results_repo(tmp_path):
    """A repository whose HEAD commits a valid calibration record: (repo, commit, bytes)."""
    repo = tmp_path / "repo"
    (repo / "results").mkdir(parents=True)
    data = json.dumps(calibration()["record"], allow_nan=False).encode()
    (repo / RESULT).write_bytes(data)
    git(repo, "init", "-q")
    git(repo, "add", RESULT)
    git(repo, "commit", "-qm", "calibration result")
    return repo, git(repo, "rev-parse", "HEAD"), data


def test_load_calibration_reads_the_committed_blob(results_repo, tmp_path, monkeypatch):
    repo, commit, data = results_repo
    # An inherited GIT_DIR must not redirect the check to another repository.
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "not-the-results-repository"))
    loaded = harness.load_calibration(RESULT, repo=repo, commit=commit)
    assert loaded["record"] == calibration()["record"] and loaded["file"] == RESULT
    assert loaded["commit"] == commit and loaded["blob"] == git(repo, "rev-parse", f"{commit}:{RESULT}")
    assert loaded["sha256"] == hashlib.sha256(data).hexdigest()
    assert harness.calibration_problems(loaded, EPS) == []
    s = harness.summarize([clean_record(eps=EPS)], EPS, BF16, calibration=loaded)
    assert s["verdict"] == "pass", s["invalid"]


def test_review_probe_an_untracked_calibration_cannot_load(results_repo):
    # Review pass 4, finding 1: an untracked record with an invented max δ of 10.5 and ε = 11
    # loaded and validated.
    repo, commit, _ = results_repo
    invented = calibration(epsilon=11.0, max_delta=10.5)["record"]
    (repo / "results/invented.json").write_text(json.dumps(invented))
    assert harness.calibration_problems(calibration(epsilon=11.0, max_delta=10.5), 11.0) == []
    with pytest.raises(ValueError):
        harness.load_calibration("results/invented.json", repo=repo, commit=commit)


@pytest.mark.parametrize("how", ["edited", "short-sha", "not-an-ancestor", "outside-repo", "nan"])
def test_load_calibration_refuses_evidence_not_bound_to_a_commit(results_repo, tmp_path, how):
    repo, commit, data = results_repo
    path = RESULT
    if how == "edited":  # the committed result was changed afterwards in the working copy
        (repo / RESULT).write_bytes(data.replace(b"0.0951", b"0.0952"))
    elif how == "short-sha":
        commit = commit[:12]
    elif how == "not-an-ancestor":  # a commit the run's checkout does not contain. Its blob
        git(repo, "checkout", "-q", "-b", "side")  # equals the working copy, so only the
        git(repo, "commit", "-q", "--allow-empty", "-m", "side")  # ancestry check can refuse it
        commit = git(repo, "rev-parse", "HEAD")
        git(repo, "checkout", "-q", "-")
        git(repo, "branch", "-q", "-D", "side")  # unreachable now, but the object exists
    elif how == "outside-repo":
        path = tmp_path / "elsewhere.json"
        path.write_bytes(data)
    else:  # committed, but with a NaN, which is not JSON
        (repo / RESULT).write_bytes(data.replace(b"0.0951", b"NaN"))
        git(repo, "commit", "-qam", "nan result")
        commit = git(repo, "rev-parse", "HEAD")
    with pytest.raises(ValueError):
        harness.load_calibration(path, repo=repo, commit=commit)


@pytest.mark.parametrize("compared,summarized", [(None, EPS), (EPS, None), (0.2, EPS)])
def test_a_comparison_from_another_tier_is_invalid(compared, summarized):
    settings = FP32 if summarized is None else BF16
    s = harness.summarize([clean_record(eps=compared)], summarized, settings, calibration())
    assert s["verdict"] == "invalid" and any("was compared with" in x for x in s["invalid"])


def test_precision_settings_reads_torchs_flags():
    torch = pytest.importorskip("torch")
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH):
        assert harness.policy_problems(harness.precision_settings({}), fp32=True) == []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        flash = harness.precision_settings({})
    assert any("math backend" in x for x in harness.policy_problems(flash, fp32=True))
    assert torch.backends.cuda.math_sdp_enabled()  # the context restored the flags


def test_reference_judge_sees_a_nonfinite_value_outside_the_top_k():
    # Review pass 2, finding 2: R's adapter checked only the values `score` returns.
    def score(model, prompt_ids, continuation, top_k=5):
        return [
            SimpleNamespace(
                token=t, token_logit=1.0, top_ids=[t], top_logits=[1.0], all_finite=(i != 1)
            )
            for i, t in enumerate(continuation)
        ]

    judge = harness.reference_judge(SimpleNamespace(score=score), model=None)
    r = harness.compare(judge([0], [1, 1, 1]), None, [1, 1, 1])
    assert r["nonfinite_steps"] == [1]
    rec = clean_record() | {"e_by_r": r}
    assert harness.summarize([rec], settings=FP32)["verdict"] == "fail"


@pytest.mark.parametrize(
    "field,value",
    [
        ("token", True),  # True == 1: coercing it hid a wrong type
        ("token", 1.0),
        ("token", "1"),
        ("top_ids", [True]),
        ("top_ids", [1.0]),
        ("top_ids", []),
        ("top_logits", ["1.0"]),
        ("top_logits", [1.0, 0.5]),  # one more logit than ids
        ("token_logit", "1.0"),
        ("token_logit", None),
    ],
)
def test_reference_judge_rejects_malformed_scores(field, value):
    # Review pass 3, finding 3: the adapter coerced R's ids, so True passed for 1.
    def score(model, prompt_ids, continuation, top_k=5):
        good = dict(token=1, token_logit=1.0, top_ids=[1], top_logits=[1.0], all_finite=True)
        return [SimpleNamespace(**(good | {field: value})) for _ in continuation]

    judge = harness.reference_judge(SimpleNamespace(score=score), model=None)
    r = harness.compare(judge([0], [1]), None, [1])
    assert r["incomplete"] and "malformed" in r["incomplete"], r
    assert harness.summarize([clean_record() | {"e_by_r": r}], settings=FP32)["verdict"] == "fail"
    o = harness.compare(judge([0], [1]), None, [1])  # the same scores from the oracle: invalid
    assert harness.summarize([clean_record() | {"e_by_o": o}], settings=FP32)["verdict"] == (
        "invalid"
    )


def test_eos_coverage_is_reported():
    s = harness.summarize([clean_record()], settings=FP32)
    assert s["eos_coverage"] == {
        "prompts_reaching_eos_under_r": 0,
        "prompts": 1,
        "note": "EOS path not exercised",
    }


def test_rank_tensor_and_list_agree():
    torch = pytest.importorskip("torch")
    logits = [0.5, 2.0, 2.0, -1.0, 2.0, 0.0]
    a = harness.rank(logits, 4)
    b = harness.rank(torch.tensor(logits), 4)
    assert a[:3] == b[:3] == ((1, 2, 4, 0), (2.0, 2.0, 2.0, 0.5), True)
    assert not harness.rank(torch.tensor([1.0, float("nan")]))[2]


@contextmanager
def canned_server(respond):
    """A loopback HTTP server whose POST handler is `respond(handler, body)`."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            respond(self, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()


def sse_head(handler, content_type="text/event-stream"):
    handler.send_response(200)
    handler.send_header("Content-Type", content_type)
    handler.end_headers()


def write_lines(handler, lines):
    handler.wfile.write(("\n".join(lines) + "\n").encode())
    handler.wfile.flush()


def keep_writing(handler, line, pause=0.0, limit=100_000):
    """Write `line` + blank line until the client hangs up (or `limit` times)."""
    try:
        for _ in range(limit):
            write_lines(handler, [line, ""])
            time.sleep(pause)
    except OSError:
        pass  # the client closed the connection, as it should


def read_one(base, **kwargs):
    return harness.stream(base, "x", 4, ignore_eos=True, vocab_size=V, **kwargs)


def test_stream_rejects_a_reply_that_is_not_an_event_stream():
    def respond(handler, body):
        sse_head(handler, "application/x-ndjson")
        write_lines(handler, events(1, 1, 1, 1))

    with canned_server(respond) as base, pytest.raises(harness.Malformed) as caught:
        read_one(base)
    assert "not text/event-stream" in caught.value.reason


def test_stream_keeps_the_lines_read_before_a_failed_read():
    # Review pass 2, finding 4: a read error discarded the events already received.
    def respond(handler, body):
        sse_head(handler)
        write_lines(handler, events(1, 2)[:4])  # two token events, then silence
        time.sleep(3)

    with canned_server(respond) as base, pytest.raises(harness.Malformed) as caught:
        read_one(base, timeout=0.5)
    assert caught.value.reason.startswith("connection: ReadTimeout")
    assert caught.value.raw[:4] == events(1, 2)[:4]


def test_stream_deadline_bounds_a_stream_that_never_ends():
    # Review pass 2, finding 5: the per-read timeout alone let a slow drip run past X3's 300 s.
    def respond(handler, body):
        sse_head(handler)
        keep_writing(handler, ": still here", pause=0.05, limit=100)  # ~5 s, then it closes

    start = time.monotonic()
    with canned_server(respond) as base, pytest.raises(harness.Malformed) as caught:
        read_one(base, timeout=5, deadline=0.5)
    assert "deadline" in caught.value.reason
    assert time.monotonic() - start < 4


def test_stream_stops_a_runaway_engine_by_count():
    def respond(handler, body):
        sse_head(handler)
        keep_writing(handler, 'data: {"token_id": 1, "text": ""}', limit=10_000)

    with canned_server(respond) as base, pytest.raises(harness.Malformed) as caught:
        read_one(base, timeout=5, deadline=30)
    assert "more than max_new_tokens=4" in caught.value.reason


def wire(lines):
    """The bytes `write_lines` puts on the wire for `lines`."""
    return ("\n".join(lines) + "\n").encode()


def timed_read(base, **kwargs):
    """read_one, expected to fail: (the Malformed, seconds taken). Timed inside the server's
    context, whose exit waits for the handler to finish."""
    start = time.monotonic()
    with pytest.raises(harness.Malformed) as caught:
        read_one(base, **kwargs)
    return caught.value, time.monotonic() - start


def test_stream_deadline_covers_a_late_close():
    # Review pass 3, finding 2: every event arrived at once and EOF came after the deadline.
    # The deadline was checked only between parsed lines, so the read returned after it.
    def respond(handler, body):
        sse_head(handler)
        write_lines(handler, events(1, 1, 1, 1))
        time.sleep(1.5)  # then the handler returns and the connection closes

    with canned_server(respond) as base:
        error, took = timed_read(base, timeout=5, deadline=0.3)
    assert "deadline" in error.reason and took < 1.2, (error.reason, took)
    assert error.wire == wire(events(1, 1, 1, 1))  # every byte received is kept


def test_stream_deadline_bounds_a_drip_without_a_line_end():
    # Review pass 3, finding 2: bytes that never finish a line kept the per-read timeout from
    # firing, and no line ever reached the deadline check.
    def respond(handler, body):
        sse_head(handler)
        try:
            for _ in range(100):  # one byte every 50 ms for ~5 s
                handler.wfile.write(b"d")
                handler.wfile.flush()
                time.sleep(0.05)
        except OSError:
            pass  # the client hung up, as it should

    with canned_server(respond) as base:
        error, took = timed_read(base, timeout=5, deadline=0.5)
    assert "deadline" in error.reason and took < 2, (error.reason, took)
    assert error.wire.startswith(b"ddd")


def test_stream_rejects_nan_and_keeps_its_bytes():
    # Review pass 4, finding 3: a final event with t_submit NaN parsed as a normal final event.
    lines = events(1, 2, 3, 4, final={"timing": TIMING | {"t_submit": math.nan}})

    def respond(handler, body):
        sse_head(handler)
        write_lines(handler, lines)

    with canned_server(respond) as base:
        error, _ = timed_read(base, timeout=5, deadline=5)
    assert "not JSON" in error.reason and b"NaN" in error.wire and error.wire == wire(lines)


def test_stream_keeps_the_bytes_of_a_partial_line():
    # Review pass 3, finding 4: decoded lines dropped the bytes of a line not yet ended.
    sent = b'data: {"token_id": 1, "text": ""}\n\ndata: {"tok'

    def respond(handler, body):
        sse_head(handler)
        handler.wfile.write(sent)
        handler.wfile.flush()
        time.sleep(2)

    with canned_server(respond) as base:
        error, _ = timed_read(base, timeout=0.5)
    assert error.reason.startswith("connection: ReadTimeout")
    assert error.wire == sent
    assert error.raw == ['data: {"token_id": 1, "text": ""}', ""]


def test_stream_rejects_a_line_that_is_not_utf8():
    def respond(handler, body):
        sse_head(handler)
        handler.wfile.write(b"data: \xff\n\n")

    with canned_server(respond) as base:
        error, _ = timed_read(base, timeout=5)
    assert "UTF-8" in error.reason and error.wire == b"data: \xff\n\n"


def test_stream_rejects_an_unterminated_last_line():
    # Bytes after the final event that never end a line: the reader must not drop them.
    sent = wire(events(1, 2, 3, 4)) + b'data: {"token_id": 1'

    def respond(handler, body):
        sse_head(handler)
        handler.wfile.write(sent)

    with canned_server(respond) as base:
        error, _ = timed_read(base, timeout=5, deadline=5)
    assert "ended inside a line" in error.reason and error.wire == sent


def test_stream_bounds_the_body_size():
    # Comment lines are not token events, so the count bound cannot stop them.
    def respond(handler, body):
        sse_head(handler)
        keep_writing(handler, ": keep-alive", limit=10_000)

    with canned_server(respond) as base:
        error, _ = timed_read(base, timeout=5, deadline=30, max_bytes=1000)
    assert "passed 1000 bytes" in error.reason and len(error.wire) > 1000


@pytest.mark.parametrize("ending", ["\r\n", "\r"])
def test_stream_accepts_every_sse_line_ending(ending):
    def respond(handler, body):
        sse_head(handler)
        handler.wfile.write(ending.join(events(1, 2, 3, 4)).encode() + ending.encode())

    with canned_server(respond) as base:
        ids, final = read_one(base, timeout=5, deadline=5)
    assert ids == [1, 2, 3, 4] and final["reason"] == "length"


def test_run_b1_records_a_malformed_final_event_with_its_bytes():
    # Review pass 3, finding 4: "reason": [] raised TypeError out of run_b1.
    lines = events(1, 1, 1, 1, final={"reason": []})
    judge = table_judge({}, default=1)

    def respond(handler, body):
        sse_head(handler)
        write_lines(handler, lines)

    with canned_server(respond) as base:
        result = harness.run_b1(
            [("p0", "x")],
            base_url=base,
            encode=lambda text: [0],
            vocab_size=V,
            eos_ids={7},
            max_new_tokens=4,
            r_score=judge,
            o_score=judge,
            r_greedy=lambda ids: [1, 1, 1, 1],
            settings=FP32,
            timeout=5,
            deadline=10,
        )
    (rec,) = result["prompts"]
    assert "reason" in rec["malformed"]["reason"]
    assert base64.b64decode(rec["malformed"]["wire"]) == wire(lines)
    assert result["summary"]["verdict"] == "fail"
    json.dumps(result)


def test_run_b1_end_to_end_over_http():
    # The whole path (two streams per prompt, the length, EOS and prompt-id checks, three
    # comparisons) against a canned SSE server and synthetic judges.
    pytest.importorskip("httpx")
    judge = table_judge({}, default=1)  # says 1 at every prefix
    # A judge that agrees with a wrong engine at prefix [0, 1, 1]: only O can catch that step.
    shares_the_bug = table_judge({(0, 1, 1): onehot(2)}, default=1)
    stream_ids = {"true": [1, 1, 1, 1], "false": [1, 1, 1, 1]}

    def respond(handler, body):
        ids = stream_ids[str(body["ignore_eos"]).lower()][: body["max_new_tokens"]]
        sse_head(handler)
        write_lines(handler, events(*ids))

    with canned_server(respond) as base:
        run = lambda r_score=judge, r_greedy=lambda ids: [1, 1, 1, 1]: harness.run_b1(  # noqa: E731
            [("p0", "x")],
            base_url=base,
            encode=lambda text: [0],
            vocab_size=V,
            eos_ids={7},
            max_new_tokens=4,
            r_score=r_score,
            o_score=judge,
            r_greedy=r_greedy,
            settings=FP32,
            timeout=5,
            deadline=10,
        )
        good = run()
        no_evidence = harness.summarize(good["prompts"])
        short_r = run(r_greedy=lambda ids: [1, 1, 1])
        short_scores = run(r_score=lambda ids, cont: judge(ids, cont)[:2])
        # Review pass 3, finding 3: R's own continuation with True for 1, or an id out of range.
        bool_r = run(r_greedy=lambda ids: [True, 1, 1, 1])
        range_r = run(r_greedy=lambda ids: [1, 1, V, 1])
        stream_ids["true"] = [1, 1, 2, 1]  # a wrong token at step 2
        bad = run()
        stream_ids["false"] = [1, 1, 2, 1]
        shared = run(shares_the_bug)
        stream_ids["false"] = [1, 1, 1, 1]
        stream_ids["true"] = [1, 1, 1]  # one token short
        short = run()
    assert good["summary"]["verdict"] == "pass", good["summary"]
    assert good["summary"]["comparisons"]["e_by_r"]["steps"] == 4
    assert no_evidence["verdict"] == "invalid"
    assert short_r["summary"]["verdict"] == "fail"
    assert any("R's own continuation has 3" in f for f in short_r["summary"]["failures"])
    assert short_scores["summary"]["verdict"] == "fail"
    assert any("2 scored steps for 4" in f for f in short_scores["summary"]["failures"])
    for bad_r in (bool_r, range_r):
        assert bad_r["summary"]["verdict"] == "fail", bad_r["summary"]
        assert any(f"not an integer in [0, {V})" in f for f in bad_r["summary"]["failures"])
        assert bad_r["prompts"][0]["r_by_o"] is None  # O never scored ids that are not ids
    assert bad["summary"]["verdict"] == "fail"
    assert bad["summary"]["comparisons"]["e_by_o"]["divergent_steps"] == 1
    assert shared["summary"]["verdict"] == "fail"
    assert shared["summary"]["comparisons"]["e_by_r"]["divergent_steps"] == 0
    assert shared["summary"]["comparisons"]["e_by_o"]["divergent_steps"] == 1
    assert short["summary"]["verdict"] == "fail"
    assert any("streamed 3 tokens" in f for f in short["summary"]["failures"])
    json.dumps(good)
