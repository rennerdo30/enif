#!/usr/bin/env bash
# Build and launch Enif (desktop GUI by default, or CLI with `cli ...`).
# Usage:
#   ./scripts/run.sh [--release]
#   ./scripts/run.sh [--release] cli <enif args...>
set -euo pipefail

cd "$(dirname "$0")/.."

PROFILE=()
if [[ "${1:-}" == "--release" ]]; then
    PROFILE+=(--release)
    shift
fi

if [[ "${1:-}" == "cli" ]]; then
    shift
    exec cargo run --package enif-cli "${PROFILE[@]}" -- "$@"
else
    exec cargo run --package enif-gui "${PROFILE[@]}"
fi
