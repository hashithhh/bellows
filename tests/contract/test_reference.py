"""Contract tests for src/bellows/reference.py (spec: docs/specs/reference.md).

The reference is B1's judge, so these tests check that it is what B1 assumes: no cache, full
recompute, fp32, and agreement with transformers.
"""

import math

import pytest
from support import TINY_CONFIG, TOL, require_module

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")
qwen3 = require_module("bellows.model.qwen3")
reference = require_module("bellows.reference")

N = 24  # new tokens per prompt in these tests


@pytest.fixture(scope="module")
def model(tiny_checkpoint):
    return qwen3.load(tiny_checkpoint, dtype=torch.float32)


@pytest.fixture(scope="module")
def oracle_greedy(tiny_checkpoint, oracle, tiny_prompts):
    """The oracle's greedy tokens and its smallest top-1/top-2 margin, per prompt."""
    out = []
    for p in tiny_prompts:
        cur, toks, margin = list(p), [], float("inf")
        for _ in range(N):
            last = oracle(tiny_checkpoint, cur)[-1]
            top2 = last.topk(2).values
            margin = min(margin, (top2[0] - top2[1]).item())
            toks.append(int(last.argmax()))
            cur.append(toks[-1])
        out.append((toks, margin))
    smallest = min(m for _, m in out)
    assert smallest >= 100 * TOL["atol"], (
        f"fixture premise broken: oracle margin {smallest:.3g} is too close to the tolerance; "
        "a greedy comparison here would be luck, not evidence"
    )
    return [t for t, _ in out]


def spy_on(monkeypatch, model):
    """Record (exact input ids, cache argument) for every forward call the reference makes, and
    make cache creation fail: the no-cache path must never allocate one behind the public call."""
    calls, real = [], model.forward

    def spy(input_ids, cache=None, *args, **kwargs):
        calls.append((input_ids.tolist(), cache))
        return real(input_ids, cache, *args, **kwargs)

    def no_cache(*args, **kwargs):
        raise AssertionError("reference.py created a KV cache")

    monkeypatch.setattr(model, "forward", spy)
    monkeypatch.setattr(model, "new_cache", no_cache)
    return calls


def one_bf16_parameter(model):
    # The last parameter, so a check of the first parameter's dtype alone is not enough.
    *_, last = model.parameters()
    last.data = last.data.to(torch.bfloat16)
    return model


def one_bf16_buffer(model):
    model.register_buffer("probe", torch.zeros(1, dtype=torch.bfloat16))
    return model


@pytest.mark.parametrize(
    "variant",
    [
        lambda path: qwen3.load(path, dtype=torch.bfloat16),
        lambda path: one_bf16_parameter(qwen3.load(path, dtype=torch.float32)),
        lambda path: one_bf16_buffer(qwen3.load(path, dtype=torch.float32)),
    ],
    ids=["all-bf16", "one-bf16-parameter", "one-bf16-buffer"],
)
def test_r1_refuses_non_fp32(tiny_checkpoint, tiny_prompts, variant):
    bad = variant(tiny_checkpoint)
    p = tiny_prompts[2]
    with pytest.raises(ValueError):
        reference.greedy(bad, p, 4)
    with pytest.raises(ValueError):
        reference.score(bad, p, [1, 2])


def test_r2_greedy_recomputes_everything(model, tiny_prompts, monkeypatch):
    p = tiny_prompts[1]
    calls = spy_on(monkeypatch, model)
    out = reference.greedy(model, p, 6)
    assert [ids for ids, _ in calls] == [p + out[:i] for i in range(6)]
    assert all(c is None for _, c in calls)


def test_r2_score_recomputes_everything(model, tiny_prompts, monkeypatch):
    p, cont = tiny_prompts[1], [5, 6, 7, 8]
    calls = spy_on(monkeypatch, model)
    reference.score(model, p, cont)
    assert [ids for ids, _ in calls] == [p + cont[:i] for i in range(len(cont))]
    assert all(c is None for _, c in calls)


def test_r3_greedy_matches_oracle(model, tiny_prompts, oracle_greedy):
    for p, want in zip(tiny_prompts, oracle_greedy, strict=True):
        assert reference.greedy(model, p, N) == want


def test_r4_score_of_greedy_is_top1(model, tiny_prompts):
    for p in tiny_prompts:
        steps = reference.score(model, p, reference.greedy(model, p, 8), top_k=3)
        assert len(steps) == 8
        for s in steps:
            assert len(s.top_ids) == len(s.top_logits) == 3
            assert s.token == s.top_ids[0]
            assert s.token_logit == s.top_logits[0]
            assert list(s.top_logits) == sorted(s.top_logits, reverse=True)


def test_r5_score_matches_oracle_on_any_continuation(model, tiny_checkpoint, oracle, tiny_prompts):
    g = torch.Generator().manual_seed(5)
    for p in tiny_prompts:
        cont = torch.randint(0, TINY_CONFIG["vocab_size"], (6,), generator=g).tolist()
        steps = reference.score(model, p, cont, top_k=5)
        assert [s.token for s in steps] == cont
        for i, s in enumerate(steps):
            want = oracle(tiny_checkpoint, p + cont[:i])[-1]
            vals, idx = want.topk(5)
            assert s.top_ids == idx.tolist()
            torch.testing.assert_close(torch.tensor(s.top_logits), vals, **TOL)
            torch.testing.assert_close(torch.tensor(s.token_logit), want[cont[i]], **TOL)


def test_r6_eos_stops_after_emitting(model, tiny_prompts):
    p = tiny_prompts[3]
    free = reference.greedy(model, p, N)
    eos = free[3]
    first = free.index(eos)
    assert reference.greedy(model, p, N, eos_ids={eos}) == free[: first + 1]
    assert reference.greedy(model, p, N, eos_ids={eos, 10_000}) == free[: first + 1]
    assert reference.greedy(model, p, N, eos_ids=()) == free


def test_r7_lengths(model, tiny_prompts):
    p = tiny_prompts[0]  # a 1-token prompt
    assert reference.greedy(model, p, 0) == []
    assert len(reference.greedy(model, p, 5)) == 5
    assert reference.score(model, p, []) == []


def test_r8_inputs_not_mutated(model, tiny_prompts):
    p = list(tiny_prompts[2])
    cont = [1, 2, 3]
    p_copy, cont_copy = list(p), list(cont)
    reference.greedy(model, p, 4)
    reference.score(model, p, cont)
    assert p == p_copy and cont == cont_copy


class _TieModel(torch.nn.Module):
    """Fake judge: ids 3 and 7 tie for the maximum, every step."""

    def __init__(self, vocab=16):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1), requires_grad=False)  # fp32
        self.vocab = vocab

    def forward(self, input_ids, cache=None, *, all_logits=False):
        rows = input_ids.numel() if all_logits else 1
        out = torch.zeros(rows, self.vocab)
        out[:, 3] = out[:, 7] = 1.0
        return out


def test_r9_tie_break_lowest_id():
    m = _TieModel()
    assert reference.greedy(m, [1, 2], 3) == [3, 3, 3]
    (s,) = reference.score(m, [1, 2], [7], top_k=2)
    assert s.top_ids == [3, 7]
    assert s.token == 7 and s.token_logit == 1.0


def test_r10_all_finite_covers_the_whole_row(model, tiny_prompts, monkeypatch):
    # Poison one entry of the logit row at a rank far below top_k, at one step only: B1 must see
    # it (B1.md §3: a non-finite logit from R fails B1), though top_logits stay finite.
    p, cont = tiny_prompts[1], [5, 6, 7, 8]
    clean = reference.score(model, p, cont)
    assert [s.all_finite for s in clean] == [True] * len(cont)
    for poison in (float("-inf"), float("nan")):
        real, calls = model.forward, []

        def forward(input_ids, cache=None, *args, _real=real, _poison=poison, **kwargs):
            out = _real(input_ids, cache, *args, **kwargs).clone()
            calls.append(None)
            if len(calls) == 3:  # step 2
                row = out[-1]
                # The lowest-ranked id that is not a candidate token, so token_logit stays finite.
                low = next(int(i) for i in row.argsort() if int(i) not in cont)
                assert low not in clean[2].top_ids
                row[low] = _poison
            return out

        monkeypatch.setattr(model, "forward", forward)
        scored = reference.score(model, p, cont)
        monkeypatch.setattr(model, "forward", real)
        assert [s.all_finite for s in scored] == [True, True, False, True], poison
        if poison == float("-inf"):  # it stays below the top-k (a NaN sorts first, so it does not)
            assert all(math.isfinite(v) for v in scored[2].top_logits)


def test_e1_empty_prompt(model):
    with pytest.raises(ValueError):
        reference.greedy(model, [], 3)
    with pytest.raises(ValueError):
        reference.score(model, [], [1])


def test_e2_bad_counts(model, tiny_prompts):
    p = tiny_prompts[2]
    with pytest.raises(ValueError):
        reference.greedy(model, p, -1)
    with pytest.raises(ValueError):
        reference.score(model, p, [1], top_k=0)
