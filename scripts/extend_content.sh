#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
test "$(cat outputs/rerank/content_joint.exit)" = 0
bash scripts/run_context.sh content_neighbors --epochs 3 --audience --coexposure --affinity --neighbors --bge --ema .982 --batch 1536 --budget 135000 --history 80 --dropout .35 --dim 192 --seed 28 --lr .0013 --extend-from outputs/rerank/content_joint
