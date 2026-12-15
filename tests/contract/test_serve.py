"""bellows.serve (Definition of shipped, item 1): one command builds the batch engine and the
server for a model directory. CPU, on the tiny Crucible (tests/conftest.py)."""

import json

import pytest
from support import require_module

torch = pytest.importorskip("torch")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
serve = require_module("bellows.serve")


def test_serves_a_converted_crucible_directory(tiny_crucible):
    from fastapi.testclient import TestClient

    app, engine = serve.build(tiny_crucible[0], device="cpu", kv_blocks=32)
    assert engine.max_len == 128                      # the model's context
    assert engine.eos_ids == {300}                    # <|endoftext|> in the tiny BPE
    engine.start()
    try:
        client = TestClient(app)
        assert client.get("/health").json() == {"status": "ok"}
        body = client.post("/generate", json={"prompt": "Once upon a time",
                                              "max_new_tokens": 5, "ignore_eos": True}).text
        events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]
        assert len(events) == 6 and events[-1]["done"] and events[-1]["reason"] == "length"
        assert "bellows_queue_depth" in client.get("/metrics").text
    finally:
        engine.stop()


def test_refuses_a_max_len_past_the_context(tiny_crucible):
    with pytest.raises(ValueError, match="context"):
        serve.build(tiny_crucible[0], device="cpu", kv_blocks=32, max_len=129)
