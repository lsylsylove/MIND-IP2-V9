#!/usr/bin/env bash
# Both V6 exports and the two calibration fits must already be available.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
root="${IP2_STORAGE:-/opt/mind-ip2-storage}"
export PYTHONPATH="$root/v6_deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
py="${IP2_PYTHON:-python}"
r=outputs/rerank
c=$r/v7_return_calibration
exec 9>"$c/export.lock"
flock 9
trap 'echo "$?" >outputs/rerank/v7_return_calibration/export.exit' EXIT
test -s "$c/learned14/test.json"
if [[ ! -s "$r/v7_selected/selection.json" ]]; then
    "$py" -u scripts/select_calibration_v7.py
fi
test -s "$c/calibration_test.json"
if [[ ! -s "$r/v7_selected/recheck/report.json" ]]; then
    "$py" -u scripts/export_calibration_v7.py test
    "$py" -u scripts/compare_exports.py "$r/v6_selected/recheck" "$r/v7_selected/recheck"
    "$py" -u scripts/audit_shift.py "$r/v6_selected/recheck" "$r/v7_selected/recheck"
fi
test -s "$c/calibration_official_test.json"
test -s "$r/v6_selected/official_test/report.json"
"$py" -u scripts/export_calibration_v7.py official_test
