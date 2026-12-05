"""B1's judge: greedy decoding with no cache, batch 1 and fp32 (spec: docs/specs/reference.md).

Slow on purpose. Every step reruns the whole sequence through the model, so nothing the engine
does to save work (a cache, batching, padding) has a counterpart here that could go wrong the
same way.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StepScore:
    token: int
    token_logit: float
    top_ids: list[int]
    top_logits: list[float]
    all_finite: bool


def check_fp32(model) -> None:
    # Every floating tensor, buffers included: one bf16 tensor is enough to change the rounding.
    tensors = [*model.parameters(), *model.buffers()]
    wrong = {str(t.dtype) for t in tensors if t.is_floating_point() and t.dtype != torch.float32}
    if wrong:
        raise ValueError(f"the reference needs an fp32 model; found {sorted(wrong)} tensors")


def device_of(model) -> torch.device:
    return next(model.parameters()).device


def last_logits(model, ids: Sequence[int]) -> torch.Tensor:
    """The last-position logit row for exactly `ids`, from a call with no cache."""
    return model(torch.tensor(list(ids), dtype=torch.long, device=device_of(model)))[-1]


def check_prompt(prompt_ids: Sequence[int]) -> list[int]:
    if len(prompt_ids) == 0:
        raise ValueError("prompt_ids is empty: there is nothing to predict from")
    return list(prompt_ids)  # a copy, so the caller's list is never touched


def greedy(model, prompt_ids: Sequence[int], max_new_tokens: int, *,
           eos_ids: Collection[int] = ()) -> list[int]:
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be at least 0, got {max_new_tokens}")
    check_fp32(model)
    sequence = check_prompt(prompt_ids)
    out: list[int] = []
    for _ in range(max_new_tokens):
        # argmax returns the first maximal index, so a tie goes to the lowest id.
        token = int(torch.argmax(last_logits(model, sequence)))
        out.append(token)
        sequence.append(token)
        if token in eos_ids:
            break
    return out


def score(model, prompt_ids: Sequence[int], continuation: Sequence[int], *,
          top_k: int = 5) -> list[StepScore]:
    if top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k}")
    check_fp32(model)
    prefix = check_prompt(prompt_ids)
    steps = []
    for token in list(continuation):
        row = last_logits(model, prefix).float().cpu()
        # A stable descending sort keeps tied logits in id order: lowest id first.
        values, ids = torch.sort(row, descending=True, stable=True)
        steps.append(StepScore(
            token=int(token),
            token_logit=float(row[token]),
            top_ids=ids[:top_k].tolist(),
            top_logits=values[:top_k].tolist(),
            all_finite=bool(torch.isfinite(row).all()),
        ))
        prefix.append(int(token))
    return steps

