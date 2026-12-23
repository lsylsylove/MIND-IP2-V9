#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
py="${IP2_PYTHON:-python}"
r=outputs/rerank
test -s "$r/cache/train/revisit.npy"
test -s "$r/cache/test/revisit.npy"
bash scripts/run_context.sh temporal_revisit_v6 --epochs 5 --last-day 11 --audience --coexposure --affinity --neighbors --containment --revisit --bge --slate-attention --pair-mix .65 --select-nonpair --ema .98 --batch 1536 --budget 126000 --dim 192 --history 100 --dropout .40 --lr .0018 --decay .86 --seed 211
"$py" scripts/cache_ranker.py "$r/temporal_revisit_v6" train "$r/v6/revisit_early.npy" --chunk 120000
