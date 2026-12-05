"""B3 driver on CPU with a tiny model and a tiny budget: the scan reaches the arithmetic."""


import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from bench import b3  # noqa: E402


def test_predictions_match_the_registration():
    assert {arm: b3.predict(arm) for arm in b3.PREDICTED} == b3.PREDICTED


def test_scan_reaches_the_arithmetic(tiny_checkpoint, monkeypatch):
    from bellows.model import qwen3

    for name, value in {"DEVICE": "cpu", "BLOCK_SIZE": 4, "BLOCKS": 40, "SLOTS": 160,
                        "MAX_CONTEXT": 32, "LENGTHS": (5, 9, 13), "NEW_TOKENS": 4,
                        "TOKEN": 7}.items():
        monkeypatch.setattr(b3, name, value)
    model = qwen3.load(tiny_checkpoint, dtype=torch.float32)
    for arm in ("paged", "padded", "exact"):
        record = b3.scan(arm, model, torch)
        assert record["resident"] == b3.predict(arm) > 0, arm
        assert record["refusal"] is not None
    assert b3.predict("paged") > b3.predict("padded")
