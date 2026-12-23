#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
py="${IP2_PYTHON:-python}"
r=outputs/rerank
name="$1"
shift
bash scripts/run_context.sh "$name" --epochs 5 --last-day 11 --audience --coexposure --affinity --neighbors --ema .98 --dropout .30 --batch 1536 --budget 140000 --seed 42 "$@"
"$py" scripts/audit_context.py "$r/$name"
"$py" scripts/compare_transfer.py "$r/temporal_neighbors" "$r/$name"
"$py" scripts/audit_pair_transfer.py "$r/$name"
