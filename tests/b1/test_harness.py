"""Self-tests of the B1 harness (tests/b1/harness.py) with synthetic judges.

They need no owner module, so they run before any engine exists. Each one pins a rule of
docs/prereg/B1.md to a case the harness must get right, including the counterexample from review of the B1 draft.
"""

import json
import math
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import harness
import pytest

V = 8  # vocabulary of the synthetic judges


def readback(sdp="math", **changes):
    """A party's arithmetic-policy read-back (B1.md §5, D7) with one SDPA backend enabled."""
    s = dict(harness.PINNED)
    s["sdp_enabled"] = {name: name == sdp for name in harness.SDP_BACKENDS}
    s["cudnn_allow_tf32"] = True
    s["deterministic_algorithms"] = False
    return s | changes


FP32 = {party: readback() for party in harness.PARTIES}  # strict tier: math everywhere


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
    # From review of the B1 draft (6140f5f, finding 1). R and E share a forward-pass bug
    # that shows only at prefix [0, 1]. E takes an allowed near-tie at step 0 (margin 0.01 <=
    # ε 0.02), reaching that prefix. R judged by O never sees [0, 1]; E judged by R agrees with
    # the bug; only E judged by O catches it.
    near_tie = [0.01, 0.0] + [-9.0] * (V - 2)
    oracle = table_judge({(0,): near_tie, (0, 0): onehot(0), (0, 1): onehot(0)})
    reference = table_judge({(0,): near_tie, (0, 0): onehot(0), (0, 1): onehot(1)})  # the bug
    e_tokens, r_tokens = [1, 1], [0, 0]
    eps = 0.02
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
    bf16 = FP32 | {"E": readback("mem_efficient")}
    s = harness.summarize(records, eps, bf16, calibration=readback("mem_efficient"))
    assert s["verdict"] == "fail"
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
    ],
)
def test_arithmetic_policy_evidence_is_required(settings):
    # Review pass 2, finding 3: no evidence, or evidence off the pinned policy, cannot pass.
    assert harness.summarize([clean_record()], settings=FP32)["verdict"] == "pass"
    s = harness.summarize([clean_record()], settings=settings)
    assert s["verdict"] == "invalid" and s["invalid"], s


def test_bf16_tier_needs_the_calibration_runs_policy():
    bf16 = FP32 | {"E": readback("mem_efficient")}
    rec = clean_record(eps=0.1)
    ok = harness.summarize([rec], 0.1, bf16, calibration=readback("mem_efficient"))
    assert ok["verdict"] == "pass", ok["invalid"]
    for calibration in (None, readback("flash"), readback("mem_efficient", allow_tf32=True)):
        s = harness.summarize([rec], 0.1, bf16, calibration=calibration)
        assert s["verdict"] == "invalid", calibration
    # A bf16 E may use any one backend, but only one, even if calibration matched it.
    two = readback() | {
        "sdp_enabled": {n: n in ("flash", "mem_efficient") for n in harness.SDP_BACKENDS}
    }
    s = harness.summarize([rec], 0.1, FP32 | {"E": two}, calibration=two)
    assert s["verdict"] == "invalid" and any("exactly one" in x for x in s["invalid"])
    s = harness.summarize(
        [rec], 0.1, bf16 | {"R": readback("mem_efficient")}, readback("mem_efficient")
    )
    assert s["verdict"] == "invalid"  # R is fp32 in every tier


@pytest.mark.parametrize("compared,summarized", [(None, 0.1), (0.1, None), (0.2, 0.1)])
def test_a_comparison_from_another_tier_is_invalid(compared, summarized):
    settings = FP32 if summarized is None else FP32 | {"E": readback("mem_efficient")}
    s = harness.summarize(
        [clean_record(eps=compared)], summarized, settings, readback("mem_efficient")
    )
    assert s["verdict"] == "invalid" and any("was compared with" in x for x in s["invalid"])


def test_precision_settings_reads_torchs_flags():
    torch = pytest.importorskip("torch")
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH):
        assert harness.policy_problems(harness.precision_settings(), fp32=True) == []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        flash = harness.precision_settings()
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
    assert bad["summary"]["verdict"] == "fail"
    assert bad["summary"]["comparisons"]["e_by_o"]["divergent_steps"] == 1
    assert shared["summary"]["verdict"] == "fail"
    assert shared["summary"]["comparisons"]["e_by_r"]["divergent_steps"] == 0
    assert shared["summary"]["comparisons"]["e_by_o"]["divergent_steps"] == 1
    assert short["summary"]["verdict"] == "fail"
    assert any("streamed 3 tokens" in f for f in short["summary"]["failures"])
    json.dumps(good)
