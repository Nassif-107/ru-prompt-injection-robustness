#!/usr/bin/env bash
# Run a heavy command with a hard memory ceiling (systemd user scope): if it goes over, the kernel stops this
# command only, and the desktop stays responsive. Usage: scripts/capped.sh [GB] command ...
set -euo pipefail
gb=10
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then gb=$1; shift; fi
exec systemd-run --user --scope --quiet -p MemoryMax=${gb}G -p MemorySwapMax=0 nice -n 10 "$@"
