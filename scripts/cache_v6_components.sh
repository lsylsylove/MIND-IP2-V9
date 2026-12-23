#!/usr/bin/env bash
# Persist logits separately from releases so weight selection never needs test labels.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
py="${IP2_PYTHON:-python}"
r=outputs/rerank
cache=$r/v6/logits
mkdir -p "$cache"
for model in "$r"/v5_selected/{fusion_v5,hybrid_v4,content_v5,bge_v5} "$r/fusion_revisit_v6"; do
    name=$(basename "$model")
    if [[ "$name" == fusion_revisit_v6 ]]; then
        test "$(cat "$r/fusion_revisit_v6.exit")" = 0
    fi
    for split in test official_test; do
        output="$cache/${name}_$split.npy"
        if [[ -e "$output" ]]; then
            "$py" - "$model" "$output" "$split" <<'PY'
from pathlib import Path
import json,sys
from scripts.stage_submission import digest
run=Path(sys.argv[1])
target=Path(sys.argv[2])
cfg=json.loads(target.with_suffix('.json').read_text())
assert cfg['split']==sys.argv[3] and cfg['run']==str(run)
assert cfg['checkpoint_sha256']==digest(run/'best.pth') and cfg['config_sha256']==digest(run/'config.json')
assert cfg['sha256']==digest(target)
PY
            continue
        fi
        # A single dev batch schedule exactly matches the stored selection.
        rows=125000
        if [[ "$split" == test ]]; then rows=400000; fi
        "$py" -u scripts/cache_ranker.py "$model" "$split" "$output" --chunk "$rows"
        if [[ "$split" == test ]]; then
            "$py" - "$output" <<'PY'
from pathlib import Path
import json,sys
report=json.loads(Path(sys.argv[1]).with_suffix('.json').read_text())
assert report['max_abs']<1e-5,report
PY
        fi
    done
done
