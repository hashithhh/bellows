"""Contract tests for src/bellows/engine.py (spec: docs/specs/engine.md)."""

import threading
import time

import pytest
from support import require_module

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")
qwen3 = require_module("bellows.model.qwen3")
engine_mod = require_module("bellows.engine")
from fakes import ScriptedModel  # noqa: E402  (needs torch, imported above)

TIMEOUT = 30


def drain(request, timeout=TIMEOUT):
    """Collect Token ids until the Done; then check that nothing follows it."""
    tokens = []
    while True:
        event = request.events.get(timeout=timeout)
        if isinstance(event, engine_mod.Done):
            break
        assert isinstance(event, engine_mod.Token), event
        tokens.append(event.token_id)
    time.sleep(0.05)
    assert request.events.empty(), "events after Done"
    return tokens, event


@pytest.fixture(scope="module")
def model(tiny_checkpoint):
    return qwen3.load(tiny_checkpoint, dtype=torch.float32)


def running(model, max_len=64, eos_ids=()):
    eng = engine_mod.Engine(model, max_len=max_len, eos_ids=eos_ids)
    eng.start()
    return eng


@pytest.fixture
def engine(model):
    eng = running(model)
    yield eng
    eng.stop()


def test_e1_tokens_match_oracle(engine, tiny_prompts, oracle_tokens):
    for p in tiny_prompts:
        tokens, done = drain(engine.submit(p, 16, ignore_eos=True))
        assert tokens == oracle_tokens(p, 16)
        assert done.reason == "length" and done.error is None


def test_e2_eos_and_length():
    script = [5, 6, 7, 9, 8, 4]
    eng = running(ScriptedModel(prompt_len=3, script=script), eos_ids={9})
    try:
        tokens, done = drain(eng.submit([1, 2, 3], 6))
        assert tokens == [5, 6, 7, 9] and done.reason == "eos"
        tokens, done = drain(eng.submit([1, 2, 3], 6, ignore_eos=True))
        assert tokens == script and done.reason == "length"
        tokens, done = drain(eng.submit([1, 2, 3], 2))
        assert tokens == [5, 6] and done.reason == "length"
    finally:
        eng.stop()


def test_e3_one_thread_owns_the_model(model, tiny_prompts, monkeypatch):
    seen, real = set(), model.forward

    def spy(*args, **kwargs):
        seen.add(threading.get_ident())
        return real(*args, **kwargs)

    monkeypatch.setattr(model, "forward", spy)
    eng = running(model)
    try:
        drain(eng.submit(tiny_prompts[1], 4))
        drain(eng.submit(tiny_prompts[2], 4))
    finally:
        eng.stop()
    assert len(seen) == 1
    assert threading.get_ident() not in seen


def test_e4_concurrent_submits_are_isolated(engine, tiny_prompts, oracle_tokens):
    results = {}

    def client(i, p):
        results[i] = drain(engine.submit(p, 12, ignore_eos=True))[0]

    threads = [threading.Thread(target=client, args=(i, p)) for i, p in enumerate(tiny_prompts)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(TIMEOUT)
    assert {i: results.get(i) for i in range(len(tiny_prompts))} == {
        i: oracle_tokens(p, 12) for i, p in enumerate(tiny_prompts)
    }


def test_e5_error_is_per_request():
    eng = running(ScriptedModel(prompt_len=2, script=[3, 4, 5, 6], fail_at=1))
    try:
        tokens, done = drain(eng.submit([1, 2], 4, ignore_eos=True))
        assert tokens == [3]
        assert done.reason == "error" and done.error
        assert eng.is_alive()
        tokens, done = drain(eng.submit([1, 2], 4, ignore_eos=True))
        assert tokens == [3, 4, 5, 6] and done.reason == "length"
    finally:
        eng.stop()


def test_e6_cache_is_per_request(model, tiny_prompts, oracle_tokens):
    eng = running(model, max_len=40)  # each request needs 36 of the 40 slots
    try:
        p = tiny_prompts[4]  # 20 tokens
        for _ in range(3):
            tokens, done = drain(eng.submit(p, 16, ignore_eos=True))
            assert done.reason == "length", done
            assert tokens == oracle_tokens(p, 16)
    finally:
        eng.stop()


def test_e7_timing_order(engine, tiny_prompts):
    _, done = drain(engine.submit(tiny_prompts[1], 4))
    assert done.t_submit <= done.t_first_token <= done.t_done


def test_e8_stop():
    slow = ScriptedModel(prompt_len=2, script=list(range(10, 110)), delay=0.05)
    eng = running(slow, max_len=256)
    first = eng.submit([1, 2], 100, ignore_eos=True)
    second = eng.submit([1, 2], 100, ignore_eos=True)  # queued behind the first
    assert isinstance(first.events.get(timeout=TIMEOUT), engine_mod.Token)
    started = time.monotonic()
    eng.stop(timeout=5)
    assert time.monotonic() - started < 5
    assert not eng.is_alive()
    for request in (first, second):
        _, done = drain(request, timeout=5)
        assert done.reason == "cancelled"
    with pytest.raises(RuntimeError):
        eng.submit([1, 2], 4)


@pytest.mark.parametrize(
    "prompt,n",
    [([], 4), ([1, 2], 0), ([1, 512], 4), ([-1, 2], 4), ([1] * 60, 8)],
    ids=["empty", "zero-new", "id==vocab", "negative-id", "too-long"],
)
def test_f1_submit_validates(engine, prompt, n):
    with pytest.raises(ValueError):
        engine.submit(prompt, n)
    tokens, done = drain(engine.submit([1, 2, 3], 2))
    assert len(tokens) == 2 and done.reason == "length"


def test_f3_submit_before_start(model):
    eng = engine_mod.Engine(model, max_len=64, eos_ids=())
    with pytest.raises(RuntimeError):
        eng.submit([1, 2], 2)
