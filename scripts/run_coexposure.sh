#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
py="${IP2_PYTHON:-python}"
base=outputs/rerank
bash scripts/run_context.sh temporal_coex --epochs 5 --last-day 11 --audience --coexposure --ema .98 --dropout .30 --batch 1536 --budget 140000 --seed 42
"$py" scripts/audit_context.py "$base/temporal_coex"
"$py" scripts/compare_transfer.py "$base/temporal_v2" "$base/temporal_coex"
