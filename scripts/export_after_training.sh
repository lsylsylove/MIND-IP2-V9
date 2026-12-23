#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
IP2_PYTHON="${IP2_PYTHON:-python}"
IP2_RUN_DIR="${1:-outputs/mind_large_bert_fast/seed42}"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
mkdir -p "$IP2_RUN_DIR"
exec 8>"$IP2_RUN_DIR/official_export.lock"
flock -n 8 || { echo 'Another export queue is active.'; exit 1; }
trap 'result=$?; printf "%s\n" "$result" > "$IP2_RUN_DIR/official_export_exit_code.txt"' EXIT
echo "Waiting for training to finish; exporting its best dev checkpoint afterwards."
# The training launcher holds this lock until exit_code.txt has been written.
exec 9>"$IP2_RUN_DIR/run.lock"
flock 9
if [[ ! -f "$IP2_RUN_DIR/exit_code.txt" ]] || [[ "$(cat "$IP2_RUN_DIR/exit_code.txt")" != 0 ]]; then
  echo 'Training did not finish successfully; automatic final submission export stopped.'
  exit 1
fi
bash scripts/prepare_official_test.sh
"$IP2_PYTHON" -u scripts/export_official_test.py \
  --config "$IP2_RUN_DIR/resolved_config.yaml" \
  --output-dir "$IP2_RUN_DIR/official_test"
echo "Ready for official website upload: $IP2_RUN_DIR/official_test/prediction.zip"
