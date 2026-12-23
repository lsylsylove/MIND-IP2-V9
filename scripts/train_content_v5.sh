#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/run_context.sh content_v5 --epochs 3 --audience --coexposure --affinity --neighbors --containment --visibility --bge --slate-attention --pair-mix .65 --select-nonpair --ema .982 --batch 1536 --budget 135000 --dim 192 --history 80 --dropout .35 --lr .00065 --decay .80 --seed 28 --extend-from outputs/rerank/v4_selected/content_v4
