#!/usr/bin/env bash
# Finish local selection and verify one release. This script has no remote submission step.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
python_exe="${IP2_PYTHON:-python}"
base=outputs/rerank
out=$base/v2_selected
"$python_exe" scripts/select_context.py --content "$base/content_v2" --hybrid "$base/hybrid_v2" --out "$out"
"$python_exe" scripts/export_context.py --blend "$out/blend.json" --out "$out/recheck"
"$python_exe" - "$out" <<'PY'
from pathlib import Path
import json,sys
d=Path(sys.argv[1])
selected=json.loads((d/'selection.json').read_text())
actual=json.loads((d/'recheck/report.json').read_text())['dev']
if actual['impressions']!=376471 or actual['invalid_auc_impressions'] or abs(actual['auc']-selected['auc'])>1e-6:
    raise ValueError('Full dev rankings did not reproduce')
PY
"$python_exe" scripts/export_context.py --blend "$out/blend.json" --out "$out/official_test" --split official_test
"$python_exe" scripts/stage_submission.py --dev "$out/recheck" --test "$out/official_test" --out output/v2
