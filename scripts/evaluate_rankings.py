"""Score submission-format ranks on labeled data, grouped by history length."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ranking_metrics import score_ranks


def evaluate(predictions, behaviors, output):
    groups = {name: dict(impressions=0, totals=np.zeros(4), counts=np.zeros(4, dtype=np.int64))
              for name in ['all', 'history_empty', 'history_1_to_4', 'history_ge_5']}
    with open(predictions) as predicted, open(behaviors) as truth:
        for line, source in itertools.zip_longest(predicted, truth):
            if line is None or source is None:
                raise ValueError('Prediction/behavior coverage mismatch')
            parts = source.rstrip('\r\n').split('\t')
            impression_id, encoded = line.rstrip('\r\n').split(' ', 1)
            if len(parts) != 5 or impression_id != parts[0]:
                raise ValueError('Impression id/order mismatch')
            candidates = parts[4].split()
            labels = [int(candidate.rsplit('-', 1)[1]) for candidate in candidates]
            ranks = json.loads(encoded)
            if len(ranks) != len(labels) or sorted(ranks) != list(range(1, len(ranks) + 1)):
                raise ValueError('Invalid rank permutation')
            metrics = score_ranks(labels, ranks)
            history_length = len(parts[3].split())
            cohort = 'history_empty' if not history_length else 'history_1_to_4' if history_length < 5 else 'history_ge_5'
            finite = np.isfinite(metrics)
            for name in ['all', cohort]:
                group = groups[name]
                group['impressions'] += 1
                group['totals'][finite] += metrics[finite]
                group['counts'][finite] += 1
    result = dict(evaluation='submission-ranks; rank 1 is highest; macro average per impression',
                  predictions=str(Path(predictions).resolve()), behaviors=str(Path(behaviors).resolve()), groups={})
    for name, group in groups.items():
        means = np.divide(group['totals'], group['counts'], out=np.full(4, np.nan), where=group['counts'] > 0)
        result['groups'][name] = dict(impressions=group['impressions'],
            invalid_auc_impressions=int(group['impressions'] - group['counts'][0]),
            **{key: float(value) if np.isfinite(value) else None
               for key, value in zip(['auc', 'mrr', 'ndcg5', 'ndcg10'], means)})
    Path(output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--behaviors', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    evaluate(args.predictions, args.behaviors, args.output)
