#!/usr/bin/env bash
# Run one isolated ranking experiment in the foreground with durable logs.
set -euo pipefail
cd "$(dirname "$0")/.."
name="${1:?provide a unique run name}"
shift
[[ $name =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
root=outputs/rerank
mkdir -p "$root"
out="$root/$name"
if [[ -e "$out" || -e "$out.log" ]]; then
  echo "Existing run $out, choose another name" >&2
  exit 1
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
trap 'echo "$?" >"$out.exit"' EXIT
"${IP2_PYTHON:-python}" -u scripts/train_context.py --out "$out" "$@" >"$out.log" 2>&1
