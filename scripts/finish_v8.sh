#!/usr/bin/env bash
# Verify dev first, then create an independent local release without touching V7.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
root="${IP2_STORAGE:-/opt/mind-ip2-storage}"
export PYTHONPATH="$root/v6_deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
py="${IP2_PYTHON:-python}"
r=outputs/rerank
d=$r/v8
exec 9>"$d/lock"
flock -n 9
trap 'echo "$?" > "$d/release.exit"' EXIT
if [[ ! -s "$d/pred_test.json" ]]; then "$py" -u scripts/predict_v8.py test; fi
if [[ ! -s "$r/v8_selected/selection.json" ]]; then "$py" -u scripts/select_v8.py; fi
if [[ ! -s "$r/v8_selected/recheck/report.json" ]]; then "$py" -u scripts/export_v8.py test; fi
"$py" -u scripts/compare_exports.py "$r/v7_selected/recheck" "$r/v8_selected/recheck"
"$py" -u scripts/audit_shift.py "$r/v7_selected/recheck" "$r/v8_selected/recheck"
if [[ -n "${IP2_CACHE_PID:-}" ]]; then
    while kill -0 "$IP2_CACHE_PID" 2>/dev/null; do sleep 5; done
    test "$(cat "$d/build_hidden.exit")" = 0
fi
if [[ ! -s "$d/features/evidence_official_test.npy" ]]; then "$py" -u scripts/build_v8.py --hidden; fi
if [[ ! -s "$d/pred_official_test.json" ]]; then "$py" -u scripts/predict_v8.py official_test; fi
"$py" -u scripts/export_v8.py official_test
