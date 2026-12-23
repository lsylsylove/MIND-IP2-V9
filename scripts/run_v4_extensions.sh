#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
common=(--epochs 4 --audience --coexposure --affinity --neighbors --containment --history 80 --dropout .35 --select-nonpair)
case "$1" in
  hybrid)
    bash scripts/run_context.sh hybrid_v4 "${common[@]}" --ip2 --ema .98 --batch 2048 --budget 160000 --seed 137 --lr .0009 --pair-mix .6 --extend-from outputs/rerank/v3_selected/hybrid_joint ;;
  content)
    bash scripts/run_context.sh content_v4 "${common[@]}" --bge --slate-attention --ema .982 --batch 1536 --budget 135000 --dim 192 --seed 28 --lr .0011 --pair-mix .65 --extend-from outputs/rerank/v3_selected/content_neighbors ;;
  *) exit 2 ;;
esac
