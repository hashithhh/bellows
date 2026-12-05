"""Capture and check a CPU-only Chrome trace on a toy linear model."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function


def capture(output):
    weights = torch.eye(8, device="cpu")
    prompt = torch.ones((4, 8), device="cpu")
    with torch.inference_mode():
        torch.nn.functional.linear(prompt, weights)
        with profile(activities=[ProfilerActivity.CPU]) as trace:
            with record_function("bellows.toy.prefill"):
                context = torch.nn.functional.linear(prompt, weights)
            for index in range(3):
                with record_function("bellows.toy.schedule"):
                    token = context[index : index + 1]
                with record_function("bellows.toy.decode"):
                    torch.nn.functional.linear(token, weights)
    trace.export_chrome_trace(str(output))

    events = json.loads(output.read_text())["traceEvents"]
    ranges = Counter(
        event["name"] for event in events
        if event.get("ph") == "X" and event.get("cat") == "user_annotation"
    )
    expected = {"bellows.toy.prefill": 1, "bellows.toy.schedule": 3, "bellows.toy.decode": 3}
    if any(ranges[name] != count for name, count in expected.items()):
        raise RuntimeError(f"missing or repeated toy profiler ranges: {ranges}")
    if not any(event.get("name") == "aten::linear" and event.get("cat") == "cpu_op" for event in events):
        raise RuntimeError("trace contains no CPU linear operator")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new path for the Chrome trace JSON")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    capture(args.output)
    print(f"CPU trace verified: {args.output}")


if __name__ == "__main__":
    main()
