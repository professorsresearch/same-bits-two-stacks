#!/usr/bin/env bash
# Tier B quick rerun: the pre-registered subset — first 40 perplexity chunks
# (a subset of the official runs) + one throughput process per file.
# Usage: scripts/quick.sh <cuda|rocm> <gpu-label>     e.g. scripts/quick.sh cuda rtx3080
set -euo pipefail
cd "$(dirname "$0")/.."
STACK="${1:?stack required (cuda|rocm)}"
GPU="${2:?gpu label required (e.g. rtx3080)}"
exec python3 harness/run_all.py --stack "$STACK" --gpu "$GPU" --quick
