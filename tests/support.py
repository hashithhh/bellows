"""Constants and helpers shared by tests/contract/ and tests/b1/."""

import json
import socket
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import pytest

# The key set and constants of the pinned config.json (Qwen/Qwen3-0.6B @ c1899de2..., written by
# transformers 4.51), with the dimensions shrunk. Two shapes of the real model are kept on purpose:
# query width (heads x head_dim = 128) differs from hidden_size (64), and two Q heads share each KV
# head. A forward pass that assumes head_dim = hidden / heads, or maps Q heads to KV heads wrongly,
# fails against the oracle.
TINY_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 510,
    "eos_token_id": 511,
    "head_dim": 32,
    "hidden_act": "silu",
    "hidden_size": 64,
    "initializer_range": 0.02,
    "intermediate_size": 128,
    "max_position_embeddings": 512,
    "max_window_layers": 2,
    "model_type": "qwen3",
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06,
    "rope_scaling": None,
    "rope_theta": 1000000,
    "sliding_window": None,
    "tie_word_embeddings": True,
    "torch_dtype": "float32",
    "transformers_version": "4.51.0",
    "use_cache": True,
    "use_sliding_window": False,
    "vocab_size": 512,
}
SEED = 0
# fp32 on CPU. Measured 2026-12-05 on this fixture: transformers' own cached and uncached logits
# differ by at most 3.6e-7, and the smallest greedy margin over 32 steps is 0.014.
TOL = {"rtol": 1e-5, "atol": 1e-5}


def require_module(name):
    """Import an owner module, or skip if it has not been written yet.

    Unlike pytest.importorskip, an ImportError raised *inside* an existing module is not
    swallowed: a broken module must fail its contract tests, not skip them.
    """
    import importlib
    import importlib.util

    try:
        spec = importlib.util.find_spec(name)
    except ModuleNotFoundError:
        spec = None
    if spec is None:
        pytest.skip(f"{name} does not exist yet", allow_module_level=True)
    return importlib.import_module(name)


def write_checkpoint(directory, state_dict, config=None):
    """Write config.json + model.safetensors the way the pinned checkpoint lays them out."""
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config or TINY_CONFIG, indent=2))
    save_file(
        {k: v.contiguous() for k, v in state_dict.items()}, str(directory / "model.safetensors")
    )
    return directory


@contextmanager
def serving(engine_mod, server_mod, model, codec, *, max_len=64, eos_ids=(), **engine_kwargs):
    """Engine + app + a real uvicorn server on a free loopback port; yields (base_url, engine).

    A real socket, not an in-process ASGI transport: httpx's ASGITransport buffers the whole body
    and would hide streaming bugs (docs/specs/server.md).
    """
    import uvicorn

    # Each cleanup is registered as soon as its resource exists, so a failure before the yield
    # (bind, app creation, a server that never starts) still stops the engine thread.
    with ExitStack() as cleanup:
        eng = engine_mod.Engine(model, max_len=max_len, eos_ids=eos_ids, **engine_kwargs)
        eng.start()
        cleanup.callback(eng.stop)
        sock = cleanup.enter_context(socket.socket())
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        app = server_mod.create_app(eng, codec)
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()

        def stop_server():
            server.should_exit = True
            thread.join(15)

        cleanup.callback(stop_server)
        deadline = time.monotonic() + 15
        while not server.started:
            assert thread.is_alive(), "server thread exited before it started"
            assert time.monotonic() < deadline, "server did not start"
            time.sleep(0.02)
        yield f"http://127.0.0.1:{port}", eng
