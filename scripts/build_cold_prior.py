"""Count exposures/clicks from training behaviors only, never dev/test labels."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from tqdm import tqdm


def build(train_dir, output):
    train_dir, output = Path(train_dir), Path(output)
    if output.exists():
        raise FileExistsError(output)
    exposure, clicks = Counter(), Counter()
    with (train_dir / 'behaviors.tsv').open() as handle:
        for line in tqdm(handle, desc='Count training clicks/exposures'):
            candidates = line.rstrip('\r\n').split('\t')[4].split()
            exposure.update(item[:-2] for item in candidates)
            clicks.update(item[:-2] for item in candidates if item.endswith('-1'))
    categories, subcategories = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    with (train_dir / 'news.tsv').open() as handle:
        for fields in csv.reader(handle, delimiter='\t', quoting=csv.QUOTE_NONE):
            nid, category, subcategory = fields[:3]
            for group in [categories[category], subcategories[category + '\t' + subcategory]]:
                group[0] += exposure[nid]
                group[1] += clicks[nid]
    data = {'global': [sum(exposure.values()), sum(clicks.values())],
            'news': {nid: [count, clicks[nid]] for nid, count in exposure.items()},
            'categories': dict(categories), 'subcategories': dict(subcategories),
            'source': str((train_dir / 'behaviors.tsv').resolve()),
            'source_size': (train_dir / 'behaviors.tsv').stat().st_size,
            'source_mtime_ns': (train_dir / 'behaviors.tsv').stat().st_mtime_ns,
            'labels_used': 'train only', 'version': 1}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data))
    print('Saved training-only prior:', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-dir', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    build(args.train_dir, args.output)
