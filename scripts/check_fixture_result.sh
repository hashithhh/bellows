#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
fixture_dir=$(mktemp -d "${TMPDIR:-/tmp}/bellows-fixture.XXXXXX")/x1
uv run --no-sync python scripts/test_measurement.py --write-fixture "$fixture_dir"

for name in samples.jsonl summary.json; do
    cmp -- "results/fixtures/x1/$name" "$fixture_dir/$name"
    printf '%s matches the checked-in fixture byte-for-byte\n' "$name"
done
