#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
IP2_STORAGE="${IP2_STORAGE:-/opt/mind-ip2-storage}"
mkdir -p "$IP2_STORAGE/data/downloads" "$IP2_STORAGE/models"
echo 'MIND research license: https://msnews.github.io/'
for split in train dev; do
  archive="$IP2_STORAGE/data/downloads/MINDlarge_${split}.zip"
  target="$IP2_STORAGE/data/MIND_large/train"
  if [[ "$split" == dev ]]; then target="$IP2_STORAGE/data/MIND_large/test"; fi
  if [[ ! -f "$target/.extracted" ]]; then
    curl --fail --location --retry 5 --retry-delay 5 --connect-timeout 30 \
      --continue-at - --output "$archive" \
      "https://huggingface.co/datasets/Recommenders/MIND/resolve/2115068f457b577f93a268fffe22373e45727d89/MINDlarge_${split}.zip"
    unzip -tq "$archive"
    mkdir -p "$target"
    unzip -oq "$archive" -d "$target"
    sha256sum "$archive" > "$archive.sha256"
    touch "$target/.extracted"
  fi
done
IP2_PYTHON="${IP2_PYTHON:-python}"
"$IP2_PYTHON" - "$IP2_STORAGE/models/bert-base-uncased" <<'PY'
import sys
import hashlib
import json
from pathlib import Path
from huggingface_hub import snapshot_download
snapshot_download(
    'google-bert/bert-base-uncased', local_dir=sys.argv[1],
    allow_patterns=['config.json', 'pytorch_model.bin', 'vocab.txt',
                    'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json'],
    max_workers=3,
)
root = Path(sys.argv[1])
manifest = {'repository': 'google-bert/bert-base-uncased', 'files': {}}
for name in ['config.json', 'pytorch_model.bin', 'vocab.txt', 'tokenizer.json', 'tokenizer_config.json']:
    filename = root / name
    digest = hashlib.sha256()
    with filename.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    metadata = root / '.cache' / 'huggingface' / 'download' / (name + '.metadata')
    manifest['files'][name] = {'sha256': digest.hexdigest(),
                             'revision': metadata.read_text().splitlines()[0]}
(root / 'source_manifest.json').write_text(json.dumps(manifest, indent=2))
PY
echo "Data and BERT files ready in $IP2_STORAGE"
