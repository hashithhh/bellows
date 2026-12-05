"""Self-tests of the B1 harness (tests/b1/harness.py) with synthetic judges.

They need no owner module, so they run before any engine exists. Each one pins a rule of
docs/prereg/B1.md to a case the harness must get right, including the counterexample from review of the B1 draft.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import harness
import pytest

V = 8  # vocabulary of the synthetic judges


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
            "e_by_r": harness.compare(reference([0], e_tokens), eps),
            "e_by_o": harness.compare(oracle([0], e_tokens), eps),
            "r_by_o": harness.compare(oracle([0], r_tokens)),
        }
    ]
    s = harness.summarize(records, eps)
    assert s["verdict"] == "fail"
    assert s["comparisons"]["e_by_r"]["divergent_steps"] == 0
    assert s["comparisons"]["r_by_o"]["divergent_steps"] == 0
    assert s["comparisons"]["e_by_o"]["divergent_steps"] == 1


def events(*tokens, final=None):
    lines = [f'data: {{"token_id": {t}, "text": ""}}' for t in tokens]
    final = {"done": True, "reason": "length", "num_tokens": len(tokens)} | (final or {})
    return [x for line in lines for x in (line, "")] + [f"data: {json.dumps(final)}", ""]


def test_read_events_accepts_the_contract():
    ids, final = harness.read_events(events(3, 4, 7), vocab_size=V)
    assert ids == [3, 4, 7] and final["reason"] == "length"


@pytest.mark.parametrize(
    "lines",
    [
        events(3, 8),  # id == vocab size
        events(3, -1),
        ['data: {"token_id": true, "text": ""}', *events(final={"num_tokens": 1})],
        ['data: {"token_id": 2.0, "text": ""}', *events(final={"num_tokens": 1})],
        ['data: {"token_id": "2", "text": ""}', *events(final={"num_tokens": 1})],
        events(3, 4)[:-2],  # no final event
        [*events(3), 'data: {"token_id": 4, "text": ""}'],  # event after the final event
        ["data: not json", *events()],
        ["event: token", *events(3)],
        events(3, 4, final={"num_tokens": 3}),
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
    ],
)
def test_read_events_rejects_malformed_streams(lines):
    with pytest.raises(harness.Malformed) as caught:
        harness.read_events(lines, vocab_size=V)
    assert caught.value.raw  # the raw lines are kept for the record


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


def clean_record(prompt="p", steps=3):
    judge = table_judge({}, default=1)
    good = harness.compare(judge([0], [1] * steps))
    return {
        "prompt": prompt,
        "stream_problems": [],
        "eos": {"ok": True},
        "r_reached_eos": False,
        "e_by_r": good,
        "e_by_o": good,
        "r_by_o": good,
    }


def nonfinite(comparison):
    rec = clean_record()
    rec[comparison] = harness.compare([harness.Step(1, float("nan"), (1,), (float("nan"),), False)])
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
    ],
    ids=["clean", "malformed", "length", "eos", "R-nonfinite", "O-nonfinite-E", "O-nonfinite-R"],
)
def test_summary_verdicts(rec, verdict):
    s = harness.summarize([rec])
    assert s["verdict"] == verdict
    json.dumps(s)


def test_tf32_makes_the_run_invalid():
    ok = {"allow_tf32": False, "fp32_precision": "none", "float32_matmul_precision": "highest"}
    assert harness.summarize([clean_record()], settings={"R": ok})["verdict"] == "pass"
    for bad in (
        {"allow_tf32": True},
        {"fp32_precision": "tf32"},
        {"float32_matmul_precision": "high"},
    ):
        s = harness.summarize([clean_record()], settings={"R": ok, "E": ok | bad})
        assert s["verdict"] == "invalid"


def test_eos_coverage_is_reported():
    s = harness.summarize([clean_record()])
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


def test_run_b1_end_to_end_over_http():
    # The whole path (two streams per prompt, the length, EOS and prompt-id checks, three
    # comparisons) against a canned SSE server and synthetic judges.
    pytest.importorskip("httpx")
    judge = table_judge({}, default=1)  # says 1 at every prefix
    # A judge that agrees with a wrong engine at prefix [0, 1, 1]: only O can catch that step.
    shares_the_bug = table_judge({(0, 1, 1): onehot(2)}, default=1)
    stream_ids = {"true": [1, 1, 1, 1], "false": [1, 1, 1, 1]}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            ids = stream_ids[str(body["ignore_eos"]).lower()][: body["max_new_tokens"]]
            final = {"prompt_token_ids": [0], "reason": "length", "timing": {}}
            payload = "\n".join(events(*ids, final=final)) + "\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(payload.encode())

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            run = lambda r_score=judge: harness.run_b1(  # noqa: E731
                [("p0", "x")],
                base_url=f"http://127.0.0.1:{server.server_port}",
                encode=lambda text: [0],
                vocab_size=V,
                eos_ids={7},
                max_new_tokens=4,
                r_score=r_score,
                o_score=judge,
                r_greedy=lambda ids: [1, 1, 1, 1],
            )
            good = run()
            stream_ids["true"] = [1, 1, 2, 1]  # a wrong token at step 2
            bad = run()
            stream_ids["false"] = [1, 1, 2, 1]
            shared = run(shares_the_bug)
            stream_ids["false"] = [1, 1, 1, 1]
            stream_ids["true"] = [1, 1, 1]  # one token short
            short = run()
        finally:
            server.shutdown()
    assert good["summary"]["verdict"] == "pass", good["summary"]["failures"]
    assert good["summary"]["comparisons"]["e_by_r"]["steps"] == 4
    assert bad["summary"]["verdict"] == "fail"
    assert bad["summary"]["comparisons"]["e_by_o"]["divergent_steps"] == 1
    assert shared["summary"]["verdict"] == "fail"
    assert shared["summary"]["comparisons"]["e_by_r"]["divergent_steps"] == 0
    assert shared["summary"]["comparisons"]["e_by_o"]["divergent_steps"] == 1
    assert short["summary"]["verdict"] == "fail"
    assert any("streamed 3 tokens" in f for f in short["summary"]["failures"])
    json.dumps(good)
