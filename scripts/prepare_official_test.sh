#!/usr/bin/env bash
set -euo pipefail
IP2_STORAGE="${IP2_STORAGE:-/opt/mind-ip2-storage}"
IP2_TARGET="$IP2_STORAGE/data/MIND_large/official_test"
IP2_ARCHIVE="$IP2_STORAGE/data/downloads/MINDlarge_test.zip"
mkdir -p "$IP2_TARGET" "$(dirname -- "$IP2_ARCHIVE")"
exec 9>"$IP2_ARCHIVE.lock"
flock 9
if [[ ! -f "$IP2_TARGET/.extracted" ]]; then
  curl --fail --location --retry 10 --retry-all-errors --retry-delay 5 --connect-timeout 30 \
    --continue-at - --output "$IP2_ARCHIVE" \
    'https://huggingface.co/datasets/Recommenders/MIND/resolve/2115068f457b577f93a268fffe22373e45727d89/MINDlarge_test.zip'
  unzip -tq "$IP2_ARCHIVE"
  unzip -oq "$IP2_ARCHIVE" -d "$IP2_TARGET"
  sha256sum "$IP2_ARCHIVE" > "$IP2_ARCHIVE.sha256"
  touch "$IP2_TARGET/.extracted"
fi
echo "Official unlabeled test files ready: $IP2_TARGET"
