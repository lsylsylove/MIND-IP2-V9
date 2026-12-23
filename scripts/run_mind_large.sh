#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
IP2_PYTHON="${IP2_PYTHON:-python}"
export PYTHONHASHSEED=42
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
IP2_CONFIG="${1:-config.paper_mind_large.yaml}"
IP2_RUN_DIR="$("$IP2_PYTHON" - "$IP2_CONFIG" <<'PYCONFIG'
import sys, yaml
print(yaml.safe_load(open(sys.argv[1]))['run_dir'])
PYCONFIG
)"
mkdir -p "$IP2_RUN_DIR"
exec 9>"${IP2_RUN_DIR}/run.lock"
flock -n 9 || { echo 'This run is already active.'; exit 1; }
if [[ -f "${IP2_RUN_DIR}/model/downstream-best.pth" ]]; then
  echo 'This run already has trained weights. Use a new run directory for a new experiment.'
  exit 1
fi
"$IP2_PYTHON" -m pip freeze > "${IP2_RUN_DIR}/environment.txt"
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git diff > "${IP2_RUN_DIR}/source.patch"
  git rev-parse HEAD > "${IP2_RUN_DIR}/upstream_commit.txt"
else
  : > "${IP2_RUN_DIR}/source.patch"
  echo "V9 source release without Git metadata" > "${IP2_RUN_DIR}/upstream_commit.txt"
fi
tar --exclude='__pycache__' -czf "${IP2_RUN_DIR}/source.tar.gz" \
  main.py src scripts tests config.yaml config.paper_mind_large.yaml config.throughput_mind_large.yaml REPRODUCTION_V9.md "$IP2_CONFIG"
set +e
"$IP2_PYTHON" -u main.py --config "$IP2_CONFIG" --mode train_test \
  2>&1 | tee -a "${IP2_RUN_DIR}/console.log"
result=${PIPESTATUS[0]}
set -e
printf '%s\n' "$result" > "${IP2_RUN_DIR}/exit_code.txt"
exit "$result"
