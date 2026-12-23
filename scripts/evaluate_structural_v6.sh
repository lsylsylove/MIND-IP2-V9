#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=14
root="${IP2_STORAGE:-/opt/mind-ip2-storage}"
export PYTHONPATH="$root/v6_deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
py="${IP2_PYTHON:-python}"
r=outputs/rerank/v6
for experiment in estimated12 estimated14; do
    target="$r/$experiment"
    args=(--until 12 --trees 75)
    if [[ "$experiment" == estimated14 ]]; then args=(--until 14 --trees 130); fi
    "$py" -u scripts/residual_tree.py --out "$target" --robust --revisit --omission --estimated "$root/cache_v6/estimated" "${args[@]}" > "$target.log" 2>&1
    if [[ "$experiment" == estimated12 ]]; then
        "$py" -u scripts/validate_residual.py "$target" day14 > "$target/day14.log" 2>&1
        cat "$target/day14.log"
    fi
    "$py" -u scripts/validate_residual.py "$target" dev > "$target/dev.log" 2>&1
    cat "$target/dev.log"
    "$py" -u scripts/score_v6.py "$target" --out "$target/full_dev.json" > "$target/full_dev.log" 2>&1
    cat "$target/full_dev.log"
done
