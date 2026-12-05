#!/usr/bin/env bash
set -euo pipefail

if (( $# == 0 )); then
    echo 'usage: scripts/with_gpu_lock.sh COMMAND [ARG ...]' >&2
    exit 2
fi

exec 9>>/tmp/bellows-gpu.lock
flock --exclusive 9
exec "$@"
