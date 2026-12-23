"""Run a small real-data/BERT integration check before the full experiment."""
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

root = Path(__file__).resolve().parents[1]
config = yaml.safe_load((root / 'config.paper_mind_large.yaml').read_text())
source = Path(config['data_dir']) / config['dataset']
smoke_data = source.parent.parent / 'smoke_data'
for stage, limit in [('train', 128), ('test', 64)]:
    target = smoke_data / config['dataset'] / stage
    target.mkdir(parents=True, exist_ok=True)
    rows, ids = [], set()
    with (source / stage / 'behaviors.tsv').open() as handle:
        for line in handle:
            parts = line.rstrip('\n').split('\t')
            history, candidates = parts[3].split(), parts[4].split()
            if len(history) < config['user_log_min']:
                continue
            if stage == 'train' and sum(x.endswith('-0') for x in candidates) < config['npratio']:
                continue
            rows.append(line)
            ids.update(history)
            ids.update(item.rsplit('-', 1)[0] for item in candidates)
            if len(rows) == limit:
                break
    (target / 'behaviors.tsv').write_text(''.join(rows))
    with (source / stage / 'news.tsv').open() as incoming, (target / 'news.tsv').open('w') as outgoing:
        for line in incoming:
            if line.split('\t', 1)[0] in ids:
                outgoing.write(line)
    shutil.copy2(source / stage / 'entity_embedding.vec', target / 'entity_embedding.vec')
config.update(data_dir=str(smoke_data), pt_epoch=1, epochs=1,
              model_dir='outputs/smoke_mind_large/model', run_dir='outputs/smoke_mind_large',
              eval_split_name='MIND-large-dev-first64-smoke-only')
run = root / config['run_dir']
run.mkdir(parents=True, exist_ok=True)
config_path = run / 'config.yaml'
config_path.write_text(yaml.safe_dump(config))
subprocess.run([sys.executable, '-u', str(root / 'main.py'), '--config', str(config_path),
                '--mode', 'train_test'], cwd=root, check=True)
