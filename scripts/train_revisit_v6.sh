#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
r=outputs/rerank
bash scripts/run_context.sh fusion_revisit_v6 --epochs 4 --last-day 14 --audience --coexposure --affinity --neighbors --containment --revisit --omission --ip2 --bge --slate-attention --pair-mix .65 --select-nonpair --ema .98 --batch 1536 --budget 110000 --dim 192 --history 100 --dropout .40 --lr .00085 --decay .82 --seed 211 --shard-rows 460000 --extend-from "$r/v5_selected/fusion_v5"
