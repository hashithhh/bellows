"""Write B10's gate prompts (bench/prereg/B10.md §3) from Crucible's held-out TinyStories file.

Deterministic: stories 1-32 of TinyStories-valid.txt (story 0 starts mid-story in that file),
each cut at the last space at or before 80, 160, 320 or 640 characters in turn, so prompt
lengths spread over the KV block sizes the G1/G2 runs need. The validation split was never
trained on (Crucible ADR-0006), so the model is not reciting.
"""

import hashlib
import json
import sys
from pathlib import Path

VALID_SHA256 = "94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4"
LIMITS = (80, 160, 320, 640)
COUNT = 32


def prompts(text):
    stories = [s.strip() for s in text.split("<|endoftext|>")]
    rows = []
    for i, story in enumerate(stories[1:COUNT + 1]):
        limit = LIMITS[i % len(LIMITS)]
        cut = story.rfind(" ", 0, limit + 1) if len(story) > limit else len(story)
        rows.append({"id": f"crucible-{i:02d}", "prompt": story[:cut]})
    return rows


def main(argv):
    source, out = Path(argv[0]), Path(argv[1])
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != VALID_SHA256:
        raise SystemExit(f"{source} is not the registered TinyStories-valid.txt")
    out.write_text("".join(json.dumps(r) + "\n" for r in prompts(raw.decode("utf-8"))),
                   encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
