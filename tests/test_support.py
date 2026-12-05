"""tests/support.py's `serving` stops the engine thread on every exit path.

Review pass 2 (finding 5): a failure before the `yield` (socket, app creation, server start)
left the started engine running, and the next test in the process inherited it.
"""

from types import SimpleNamespace

import pytest
from support import serving

pytest.importorskip("uvicorn")


class Engine:
    def __init__(self, model, max_len, eos_ids):
        self.started = self.stopped = 0

    def start(self):
        self.started += 1

    def stop(self):
        self.stopped += 1


def test_engine_stops_when_the_app_cannot_be_created():
    made = []

    def make_engine(*args, **kwargs):
        made.append(Engine(*args, **kwargs))
        return made[-1]

    def create_app(engine, codec):
        raise RuntimeError("app creation failed")

    with pytest.raises(RuntimeError, match="app creation failed"):
        with serving(
            SimpleNamespace(Engine=make_engine),
            SimpleNamespace(create_app=create_app),
            model=None,
            codec=None,
        ):
            pass
    assert made and made[0].started == 1 and made[0].stopped == 1


def test_engine_stops_after_a_normal_exit():
    made = []

    def make_engine(*args, **kwargs):
        made.append(Engine(*args, **kwargs))
        return made[-1]

    async def app(scope, receive, send):  # a server that starts and answers nothing
        if scope["type"] == "lifespan":
            while (await receive())["type"] != "lifespan.shutdown":
                await send({"type": "lifespan.startup.complete"})
            await send({"type": "lifespan.shutdown.complete"})

    with serving(
        SimpleNamespace(Engine=make_engine),
        SimpleNamespace(create_app=lambda e, c: app),
        model=None,
        codec=None,
    ) as (base, engine):
        assert base.startswith("http://127.0.0.1:") and engine.stopped == 0
    assert made[0].stopped == 1
