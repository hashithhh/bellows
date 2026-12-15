"""Convert a Crucible checkpoint into a Bellows model directory (bench/prereg/B10.md §2).

    python -m scripts.convert_crucible <crucible checkpoint .pt> <tokenizer .model> <out dir>

Writes config.json (the checkpoint's own `model_config` plus "architecture": "crucible" and the
EOS id), model.safetensors (every tensor in fp32, unchanged, under Crucible's names), a copy of the
tokenizer as tokenizer.model, and SOURCE.json with the inputs' sha256. The tied head is dropped
after checking it is the embedding (safetensors refuses shared tensors, and the loader ties it
back). Then it reads the file back and checks each tensor equal to the checkpoint's.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert(state_dict, model_config, tokenizer_model, out, *, source=None):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from bellows.model.crucible_bpe import Tokenizer

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    tensors = {k: v.detach().to("cpu", torch.float32).contiguous() for k, v in state_dict.items()}
    head = tensors.pop("lm_head.weight", None)
    if head is not None and not torch.equal(head, tensors["embedding.weight"]):
        raise ValueError("lm_head.weight differs from embedding.weight: not a tied checkpoint")
    tokenizer = Tokenizer()
    tokenizer.load(str(Path(tokenizer_model).with_suffix("")))
    if tokenizer.vocab_size != model_config["vocab_size"]:
        raise ValueError(f"tokenizer has {tokenizer.vocab_size} ids, model "
                         f"{model_config['vocab_size']}")
    config = {**model_config, "architecture": "crucible",
              "eos_token_id": tokenizer.special_tokens["<|endoftext|>"]}
    (out / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    save_file(tensors, str(out / "model.safetensors"))
    shutil.copyfile(tokenizer_model, out / "tokenizer.model")
    with safe_open(str(out / "model.safetensors"), framework="pt") as f:
        if set(f.keys()) != tensors.keys():
            raise RuntimeError("written tensor names differ from the checkpoint's")
        for name, tensor in tensors.items():
            if not torch.equal(f.get_tensor(name), tensor):
                raise RuntimeError(f"{name} changed in conversion")
    record = {"tokenizer.model": sha256(out / "tokenizer.model"),
              "model.safetensors": sha256(out / "model.safetensors"), **(source or {})}
    (out / "SOURCE.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return out


def main(argv):
    import torch

    checkpoint, tokenizer_model, out = map(Path, argv)
    # weights_only=False: Crucible's checkpoint also holds a numpy RNG state. Only for a file
    # whose sha256 is recorded below (and registered in B10.md for the counted runs).
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    convert(saved["model"], saved["model_config"], tokenizer_model, out,
            source={"checkpoint": checkpoint.name, "checkpoint_sha256": sha256(checkpoint),
                    "checkpoint_step": saved.get("step")})
    print(json.dumps(json.loads((out / "SOURCE.json").read_text()), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
