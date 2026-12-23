"""Check complete hidden-test coverage without loading a model or using a GPU."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.submission import iter_impressions


def audit(directory):
    directory = Path(directory)
    with (directory / 'news.tsv').open() as handle:
        news = {line.split('\t', 1)[0] for line in handle}
    counts = dict(articles=len(news), impressions=0, candidates=0,
                  empty_history_impressions=0, short_history_impressions=0)
    missing = set()
    for impression_id, history, candidates in iter_impressions(directory / 'behaviors.tsv'):
        counts['impressions'] += 1
        counts['candidates'] += len(candidates)
        counts['empty_history_impressions'] += int(not history)
        counts['short_history_impressions'] += int(0 < len(history) < 5)
        missing.update(nid for nid in history + candidates if nid not in news)
    if missing:
        raise ValueError(f'Missing metadata for {len(missing)} news ids: {sorted(missing)[:20]}')
    report = dict(test_dir=str(directory.resolve()), all_candidates_unlabeled=True,
                  missing_news_ids=0, **counts)
    (directory / 'audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory')
    audit(parser.parse_args().directory)
