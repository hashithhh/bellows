"""bench/b5.py's analysis (B5.md §3–§5) on a real CPU batch-engine trace and on tampered copies.

The cohort here is smaller than the registered 12 × 4 (the lively tiny model, block size 4), so
the test sets the module's client counts to match; the checks themselves are the registered ones.
"""

import copy
import time

import pytest
from support import require_module

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")
qwen3 = require_module("bellows.model.qwen3")
batch_mod = require_module("bellows.batch_engine")
engine_mod = require_module("bellows.engine")
from bellows.kv.allocator import KVPool  # noqa: E402

from bench import b5  # noqa: E402

N = 32


@pytest.fixture(scope="module")
def cohort(lively_checkpoint, lively_cases):
    model = qwen3.load(lively_checkpoint, dtype=torch.float32)
    pool = KVPool(model.config, 20, block_size=4, dtype=torch.float32, device="cpu")
    eng = batch_mod.BatchEngine(model, max_len=128, eos_ids=(), kv_pool=pool, max_batch=16,
                                trace=True)
    eng.start()
    try:
        submitted = []
        for k, (p, _) in enumerate(lively_cases[:6]):
            t_send = time.perf_counter_ns()
            submitted.append((k, t_send, eng.submit(p, N, ignore_eos=True)))
        requests = []
        for k, t_send, r in submitted:
            tokens = []
            while not isinstance(event := r.events.get(timeout=60), engine_mod.Done):
                tokens.append(event.token_id)
            final = {"reason": event.reason, "num_tokens": len(tokens),
                     "timing": {"t_submit": event.t_submit}}
            requests.append({"client": k, "k": 0, "max_new_tokens": N, "tokens": tokens,
                             "final": final, "problem": None, "t_send_ns": t_send,
                             "t_eof_ns": time.perf_counter_ns(), "valid": True,
                             "prompt_ids_ok": True})
    finally:
        eng.stop()
    return eng.trace, requests


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(b5, "CLIENTS", 6)
    monkeypatch.setattr(b5, "REQUESTS_PER_CLIENT", 1)
    monkeypatch.setattr(b5, "BLOCK_SIZE", 4)


def test_real_trace_is_bounded_and_preempted(cohort, small):
    trace, requests = cohort
    a = b5.analyze(trace, copy.deepcopy(requests))
    assert a["failures"] == [] and a["preemption_exercised"] and a["preemptions"] > 0
    assert len(a["request_total_wait_ms"]) == 6 and a["max_wait_ms"] > 0


def test_overtaken_head_fails(cohort, small):
    trace, requests = cohort
    bad = copy.deepcopy(trace)
    d = next(e for e in bad if e["ev"] == "decision" and len(e["waiting"]) >= 2
             and e["admitted"])
    d["admitted"] = [d["waiting"][1]]
    assert any("out of order" in f for f in b5.analyze(bad, copy.deepcopy(requests))["failures"])


def test_eligible_head_left_waiting_fails(cohort, small):
    trace, requests = cohort
    bad = copy.deepcopy(trace)
    d = next(e for e in bad if e["ev"] == "decision" and e["at_stop"]["head"] is not None
             and not e["preempted"])
    d["at_stop"] |= {"running_count": 0, "budget_left": 10**6, "free_blocks": 10**6}
    assert any("passed over" in f for f in b5.analyze(bad, copy.deepcopy(requests))["failures"])


def test_unmatched_or_short_stream_fails(cohort, small):
    trace, requests = cohort
    reqs = copy.deepcopy(requests)
    reqs[0]["final"]["timing"]["t_submit"] = -1.0
    reqs[1]["tokens"] = reqs[1]["tokens"][:-1]
    failures = b5.analyze(trace, reqs)["failures"]
    assert any("0 arrivals match" in f for f in failures)
    assert any("client read" in f for f in failures)


def test_carried_over_request_is_a_failure_not_a_crash(cohort, small):
    trace, requests = cohort
    bad = copy.deepcopy(trace)
    f = next(e for e in bad if e["ev"] == "forward")
    f["rows"] = f["rows"] + [[999, "resume", 3, [1, 2, 3]]]
    bad.insert(bad.index(f), {"ev": "preempt", "arrival": 999, "t_ns": f["t_ns"], "step": 0,
                              "streamed": 1, "generated": [1], "released": 1})
    failures = b5.analyze(bad, copy.deepcopy(requests))["failures"]
    assert any("earlier cohort" in x for x in failures)


def test_one_lost_victim_fails_but_does_not_untest_the_policy(cohort, small):
    """§3 needs one victim that streamed, resumed and finished; another victim lost is a §5
    failure, not an untested policy."""
    trace, requests = cohort
    victims = []
    for e in trace:
        if e["ev"] == "preempt" and e["streamed"] >= 1 and e["arrival"] not in victims:
            victims.append(e["arrival"])
    assert len(victims) >= 2, victims
    bad = [e for e in copy.deepcopy(trace)
           if not (e["ev"] == "finish" and e["arrival"] == victims[0])]
    a = b5.analyze(bad, copy.deepcopy(requests))
    assert a["preemption_exercised"] and a["failures"]


def test_a_victim_that_errored_does_not_exercise_the_policy(cohort, small):
    trace, requests = cohort
    bad = copy.deepcopy(trace)
    victims = {e["arrival"] for e in bad if e["ev"] == "preempt"}
    for e in bad:
        if e["ev"] == "finish" and e["arrival"] in victims:
            e["reason"] = "error"
    assert not b5.analyze(bad, copy.deepcopy(requests))["preemption_exercised"]


def test_broken_oracle_is_invalid_unless_the_policy_already_failed():
    n = b5.WARMUP + b5.N
    cohorts = [cohort_record(c, True) for c in range(n)]
    broken = lambda _: {"pass": False, "invalid": [(0, "e_by_o")]}  # noqa: E731
    assert b5.judge_campaign({"cohorts": cohorts}, broken)["verdict"] == "INVALID"
    cohorts[2]["analysis"]["failures"] = ["decision 4 passed over an eligible head"]
    assert b5.judge_campaign({"cohorts": cohorts}, broken)["verdict"] == "FAIL"


def test_vocab_size_is_the_pinned_models():
    from scripts.b1_gpu import VOCAB_SIZE

    assert b5.VOCAB_SIZE == VOCAB_SIZE


def cohort_record(c, exercised):
    return {"cohort": c, "warmup": c < b5.WARMUP, "requests": [],
            "analysis": {"preemption_exercised": exercised, "prompt_ids_ok": True,
                         "failures": [], "max_wait_ms": 1.0, "preemptions": int(exercised),
                         "longest": None}}


def passing(_):
    return {"pass": True}


def test_campaign_needs_every_cohort_to_preempt():
    n = b5.WARMUP + b5.N
    good = {"cohorts": [cohort_record(c, True) for c in range(n)]}
    assert b5.judge_campaign(good, passing)["verdict"] == "BOUNDED ON THIS WORKLOAD"
    # The last cohort missed preemption (the party wrote it, then stopped): never "bounded".
    last = {"cohorts": [cohort_record(c, c < n - 1) for c in range(n)],
            "stopped": f"cohort {n - 1} exercised no preemption (§3)"}
    assert b5.judge_campaign(last, passing)["verdict"] == "INVALID"
    early = {"cohorts": [cohort_record(0, True), cohort_record(1, False)]}
    assert b5.judge_campaign(early, passing)["verdict"] == "INVALID"


def test_policy_failure_is_not_hidden_as_invalid():
    """An eligible head passed over in the last cohort is a FAIL, and a FAIL observed before a
    later cohort went untested still stands; a prompt-id mismatch is invalid before scoring."""
    n = b5.WARMUP + b5.N
    cohorts = [cohort_record(c, True) for c in range(n)]
    cohorts[-1]["analysis"]["failures"] = ["decision 9 passed over an eligible head"]
    assert b5.judge_campaign({"cohorts": cohorts}, passing)["verdict"] == "FAIL"
    untested = [cohort_record(0, True), cohort_record(1, True), cohort_record(2, False)]
    untested[1]["analysis"]["failures"] = ["decision 3 passed over an eligible head"]
    record = {"cohorts": untested, "stopped": "cohort 2 exercised no preemption (§3)"}
    assert b5.judge_campaign(record, passing)["verdict"] == "FAIL"
    untested[1]["analysis"]["prompt_ids_ok"] = False

    def never(_):
        raise AssertionError("the judges ran on a prompt-id mismatch")

    assert b5.judge_campaign(record, never)["verdict"] == "INVALID"


def test_client_holds_the_stream_to_the_server_contract():
    """A 200 with the wrong content type and a malformed final event is not a valid request, and
    a request without a final event is a broken chain, not a prompt-id mismatch."""
    import asyncio
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from scripts import b1_run_support as support

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b'data: ' + json.dumps({"done": False, "error": "x"}).encode()
                             + b"\n\n")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        rec = asyncio.run(b5.one_request(url, 0, 0, support.load_harness()))
        assert not rec["valid"] and rec["problem"] and rec["prompt_ids_ok"] is None
        records = asyncio.run(b5.cohort(url, support.load_harness()))
        assert len(records) == b5.CLIENTS  # each client stopped after its invalid first request
    finally:
        server.shutdown()
        server.server_close()


def test_failed_warmup_is_not_bounded():
    n = b5.WARMUP + b5.N
    cohorts = [cohort_record(c, True) for c in range(n)]
    cohorts[0]["analysis"]["failures"] = ["47 client records"]
    assert b5.judge_campaign({"cohorts": cohorts}, passing)["verdict"] == "FAIL"


def b5_summary(**changes):
    from scripts.b1_batch_verdict import REGISTERED

    from scripts.b1_batch_verdict import GPU_NAME

    gpu = {"gpu_name": GPU_NAME}
    return {**REGISTERED, "preregistration_file": "bench/prereg/B5.md", "dtype": "bf16",
            "valid": True, "invalid_reasons": [], "git_sha": "c", "git_dirty": False,
            "environment_start": gpu, "environment_end": gpu, **changes}


def test_finalize_needs_a_valid_registered_measurement(tmp_path):
    from scripts import b1_run_support as support

    def final(summary, b5_json=True, **b5_fields):
        for name in ("summary.json", "verdict.json", "b5.json"):
            (tmp_path / name).unlink(missing_ok=True)
        if b5_json:
            support.write_json(tmp_path / "b5.json", {"verdict": "BOUNDED ON THIS WORKLOAD",
                                                      "provisional": True, "problems": [],
                                                      "failures": [], **b5_fields})
        support.write_json(tmp_path / "summary.json", summary)
        return b5.finalize(tmp_path)

    assert final(b5_summary())["verdict"] == "BOUNDED ON THIS WORKLOAD"
    for bad in (b5_summary(invalid_reasons=["end: power"], valid=False),
                {k: v for k, v in b5_summary().items() if k != "valid"},
                b5_summary(expected_power_limit_w=75.0), b5_summary(dtype="fp32"),
                b5_summary(environment_end={"gpu_name": "NVIDIA GeForce RTX 4090"})):
        assert final(bad)["verdict"] == "INVALID", bad
    # A FAIL before the registered §3 stop survives the short sample file that stop leaves,
    # and only that: a power problem beside it still makes the attempt INVALID.
    short = "workload: ValueError: expected 1 warm-up and 5 measured rows, got 3 total"
    stopped = {"verdict": "FAIL", "stopped": "cohort 2 exercised no preemption (§3)"}
    assert final(b5_summary(valid=False, invalid_reasons=[short]), **stopped)["verdict"] == "FAIL"
    assert final(b5_summary(valid=False, invalid_reasons=[short, "end: power"]),
                 **stopped)["verdict"] == "INVALID"
    assert final(b5_summary(valid=False, invalid_reasons=[short]),
                 verdict="FAIL")["verdict"] == "INVALID"
    # A failed start check never launches B5: still a verdict, with the wrapper's reason.
    v = final(b5_summary(invalid_reasons=["start: AC offline"], valid=False), b5_json=False)
    assert v["verdict"] == "INVALID" and "measurement: start: AC offline" in v["reasons"]


def test_preconditions_bind_verdict_to_its_attempt(tmp_path, monkeypatch):
    """A PASS verdict.json from another attempt, an invalid measurement or a wrong pool beside it
    does not satisfy B5 §1."""
    import subprocess

    from scripts import b1_batch_verdict as final
    from scripts import b1_gpu
    from scripts import b1_run_support as support

    monkeypatch.setattr(b1_gpu, "input_problems", lambda _: [])
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()

    def attempt(name, run, sending, blocks, verdict_sha=head, invalid=(), b1_verdict="PASS",
                **summary):
        d = tmp_path / name
        d.mkdir()
        support.write_json(d / "b1.json", {
            "tier": "bf16", "e_backend": "mem_efficient",
            "batch_verdict": {"verdict": b1_verdict, "provisional": True},
            "batch": {"sending": sending, "max_batch": 16, "token_budget": 2048},
            "kv_cache": {"blocks": blocks, "block_size": 16, "prefix_cache": False}})
        support.write_json(d / "summary.json", {
            **final.REGISTERED, "dtype": "bf16", "git_sha": head, "git_dirty": False,
            "environment_start": {"gpu_name": final.GPU_NAME},
            "environment_end": {"gpu_name": final.GPU_NAME},
            "valid": not invalid, "invalid_reasons": list(invalid), **summary})
        inputs = {f: final.file_sha256(d / f) for f in ("b1.json", "summary.json")}
        support.write_json(d / "verdict.json", {"verdict": "PASS", "provisional": "PASS",
                                                "coverage_run": run, "git_sha": verdict_sha,
                                                "inputs_sha256": inputs})
        return d

    root = b5.Path(b5.__file__).resolve().parents[1]
    g1, g2 = attempt("g1", "G1", "staggered", 320), attempt("g2", "G2", "all", 64)
    assert b5.precondition_problems(root, "m", g1, g2) == []
    stale = attempt("stale", "G2", "all", 64, verdict_sha="0" * 40)
    assert b5.precondition_problems(root, "m", g1, stale)
    invalid = attempt("invalid", "G2", "all", 64, invalid=["power"])
    assert b5.precondition_problems(root, "m", g1, invalid)
    tiny = attempt("tiny", "G2", "all", 1)
    assert b5.precondition_problems(root, "m", g1, tiny)
    hot = attempt("hot", "G2", "all", 64, expected_power_limit_w=75.0)
    assert b5.precondition_problems(root, "m", g1, hot)
    # A PASS verdict.json copied beside another same-commit attempt whose b1.json failed.
    borrowed = attempt("borrowed", "G2", "all", 64, b1_verdict="FAIL")
    (borrowed / "verdict.json").write_bytes((g2 / "verdict.json").read_bytes())
    problems = b5.precondition_problems(root, "m", g1, borrowed)
    assert any("judged b1.json" in p for p in problems), problems


def test_b5_accepts_a_pass_finalized_under_adr018():
    assert b5.provisional_want({"provisional": "PASS"}) == "PASS"
    assert b5.provisional_want({"provisional": "FAIL",
                                "adr018": {"identity_failures_replaced": 7}}) == "FAIL"
    assert b5.provisional_want({"provisional": "FAIL",
                                "adr018": {"identity_failures_replaced": 0}}) == "PASS"
    assert b5.provisional_want({"provisional": "FAIL"}) == "PASS"
