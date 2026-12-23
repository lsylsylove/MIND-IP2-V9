#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/run_context.sh fusion_v5 --epochs 8 --audience --coexposure --affinity --neighbors --containment --ip2 --bge --slate-attention --pair-mix .65 --select-nonpair --ema .98 --batch 1536 --budget 126000 --dim 192 --history 100 --dropout .40 --lr .0018 --decay .86 --seed 211
