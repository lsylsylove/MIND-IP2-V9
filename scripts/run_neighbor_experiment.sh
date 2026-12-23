#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
py="${IP2_PYTHON:-python}"
base=outputs/rerank
bash scripts/run_context.sh temporal_neighbors --epochs 5 --last-day 11 --audience --coexposure --affinity --neighbors --ema .98 --dropout .30 --batch 1536 --budget 140000 --seed 42
"$py" scripts/audit_context.py "$base/temporal_neighbors"
"$py" scripts/compare_transfer.py "$base/temporal_joint" "$base/temporal_neighbors"
"$py" scripts/audit_pair_transfer.py "$base/temporal_neighbors"
# Choose the hybrid feature set without consulting the hidden test set.
flags=()
if "$py" - "$base" <<'PY'
import sys,json
from pathlib import Path
p=Path(sys.argv[1])
def read(k):
    return json.loads((p/'pair_interest'/f'paired_temporal_{k}.json').read_text())
a,b=read('joint'),read('neighbors')
delta=sum((b[d]['routed']-a[d]['routed'])*a[d]['impressions'] for d in ('12','13','14'))/1363386
print('Increment on three held-out days including pair routing',delta)
sys.exit(0 if delta>.0003 and b['15']['routed']>a['15']['routed']-.001 else 1)
PY
then
    flags+=(--neighbors)
fi
bash scripts/run_context.sh hybrid_joint --epochs 6 --audience --coexposure --affinity "${flags[@]}" --ip2 --ema .98 --batch 2048 --budget 160000 --history 80 --dropout .35 --seed 137
