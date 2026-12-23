#!/usr/bin/env bash
# Freeze the selected local models. Generate one test archive and leave upload to the user.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
py="${IP2_PYTHON:-python}"
r=outputs/rerank
out="$r/v3_selected"
if [[ -d "$r/content_neighbors" && ! -f "$r/content_neighbors.exit" ]]; then
  for ((i=0;i<180;i++)); do
    [[ -e "$r/content_neighbors.exit" ]] && break
    sleep 5
  done
fi
test "$(cat "$r/content_neighbors.exit")" = 0
"$py" scripts/select_routed.py --out "$out" --content "$r/content_joint"
"$py" scripts/export_context.py --pair-route --blend "$out/blend.json" --out "$out/recheck"
"$py" scripts/compare_exports.py "$r/v2_selected/recheck" "$out/recheck"
"$py" scripts/audit_shift.py "$r/v2_selected/recheck" "$out/recheck"
"$py" - "$out" <<'PY'
from pathlib import Path
import json,sys
p=Path(sys.argv[1])
selected=json.loads((p/'selection.json').read_text())
actual=json.loads((p/'recheck/report.json').read_text())['dev']
for name in ['auc','mrr','ndcg5','ndcg10']:
    if abs(selected[name]-actual[name])>1e-6:
        raise ValueError(f'Full dev {name} did not reproduce')
if actual['impressions']!=376471 or actual['invalid_auc_impressions'] or actual['auc']<.77270:
    raise ValueError('Incomplete or weaker local rankings')
PY
"$py" scripts/export_context.py --pair-route --blend "$out/blend.json" --out "$out/official_test" --split official_test
"$py" scripts/stage_submission.py --dev "$out/recheck" --test "$out/official_test" --out output/v3
