#!/usr/bin/env bash
set -euo pipefail

exec "${BELLOWS_PYTHON:-python3}" "$(dirname -- "${BASH_SOURCE[0]}")/run_mutants.py" "$@"
