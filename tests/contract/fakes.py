"""Test doubles that follow the owner modules' *interfaces* only (docs/specs/).

ScriptedModel stands in for model/qwen3.py when a test needs to choose the tokens: EOS at a set
step, a slow forward, a failure. ByteCodec stands in for the tokenizer: one id per UTF-8 byte, so
every non-ASCII character is split across tokens, as the real byte-level BPE does for rare ones.
IdCodec writes ids as text ("12 400 7"), so a test can send any id sequence through the server.
"""

import time
from types import SimpleNamespace

import torch


class FakeCache:
    def __init__(self, max_len):
        self.max_len, self.n = max_len, 0

    def __len__(self):
        return self.n


class ScriptedModel(torch.nn.Module):
    """Emits script[k] as the k-th generated token, whatever path the engine takes to get there.

    The step is worked out from how many tokens the cache has seen, so it works for a one-shot
    prefill or a token-by-token one. `fail_at` raises once, at that step, then behaves.
    `gate_at` holds the forward for that step until `gate` is set (at most 30 s).
    """

    def __init__(
        self, prompt_len, script, *, vocab=512, delay=0.0, fail_at=None, gate=None, gate_at=None
    ):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1), requires_grad=False)  # fp32, like the model
        self.config = SimpleNamespace(vocab_size=vocab)
        self.prompt_len, self.script, self.vocab = prompt_len, list(script), vocab
        self.delay, self.fail_at = delay, fail_at
        self.gate, self.gate_at = gate, gate_at

    def new_cache(self, max_len):
        return FakeCache(max_len)

    def forward(self, input_ids, cache=None, *, all_logits=False):
        t = input_ids.numel()
        if cache is not None:
            if len(cache) + t > cache.max_len:
                raise ValueError("cache overflow")
            cache.n += t
            total = cache.n
        else:
            total = t
        if self.delay:
            time.sleep(self.delay)
        step = total - self.prompt_len
        if self.gate is not None and step == self.gate_at:
            self.gate.wait(30)
        if self.fail_at is not None and step == self.fail_at:
            self.fail_at = None
            raise RuntimeError("injected failure")
        token = self.script[step] if 0 <= step < len(self.script) else 0
        out = torch.zeros(t if all_logits else 1, self.vocab)
        out[:, token] = 1.0
        return out


class ByteCodec:
    """encode: UTF-8 bytes as ids. decode: ids < 256 are bytes, others print as <id>."""

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        raw = b"".join(bytes([i]) if i < 256 else f"<{i}>".encode() for i in ids)
        return raw.decode("utf-8", errors="replace")


class IdCodec:
    """encode("12 400 7") -> [12, 400, 7]; decode is the inverse (one space before each id)."""

    def encode(self, text):
        return [int(x) for x in text.split()]

    def decode(self, ids):
        return "".join(f" {i}" for i in ids)
