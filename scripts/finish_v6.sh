#!/usr/bin/env bash
# Rebuild both splits from the selected model scores. Stage only if dev reproduces.
set -euo pipefail
cd "$(dirname "$0")/.."
root="${IP2_STORAGE:-/opt/mind-ip2-storage}"
export PYTHONPATH="$root/v6_deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
py="${IP2_PYTHON:-python}"
r=outputs/rerank
trap 'echo "$?" >outputs/rerank/v6/export.exit' EXIT
test -s "$r/v6_selected/selection.json"
test -s "$r/v6/logits/fusion_revisit_v6_official_test.json"
"$py" -u scripts/export_v6.py test
"$py" -u scripts/compare_exports.py "$r/v5_selected/recheck" "$r/v6_selected/recheck"
"$py" -u scripts/audit_shift.py "$r/v5_selected/recheck" "$r/v6_selected/recheck"
"$py" -u scripts/export_v6.py official_test
