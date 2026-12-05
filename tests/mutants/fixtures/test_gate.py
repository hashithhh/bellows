import pytest

from toy_decode import generate


@pytest.mark.parametrize(
    "prompt,limit,tokens",
    [([2, 1], 3, [4, 8, 13]), ([2, 6], 4, [9]), ([6], 2, [8, 11]), ([8], 0, [])],
)
def test_fixture_greedy_stream(prompt, limit, tokens):
    assert generate(prompt, limit) == tokens
