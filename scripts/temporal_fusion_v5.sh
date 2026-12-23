#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
py="${IP2_PYTHON:-python}"
r=outputs/rerank
# Exclude IP2 because the supervised IP2 encoder was trained on all six days.
bash scripts/run_context.sh temporal_fusion_v5 --epochs 5 --last-day 11 --audience --coexposure --affinity --neighbors --containment --bge --slate-attention --pair-mix .65 --select-nonpair --ema .98 --batch 1536 --budget 126000 --dim 192 --history 100 --dropout .40 --lr .0018 --decay .86 --seed 211
"$py" scripts/audit_context.py "$r/temporal_fusion_v5"
"$py" scripts/audit_pair_transfer.py "$r/temporal_fusion_v5"
"$py" scripts/audit_cold_days.py "$r/temporal_containment" "$r/temporal_fusion_v5" --out "$r/cold_fusion_v5.json"
