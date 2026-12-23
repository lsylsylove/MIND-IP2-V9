"""Evaluate a small smoothing grid on dev cold users without rerunning IP2."""
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.popularity import ColdStartPrior
from src.ranking_metrics import score_ranks
from src.submission import ranks_from_scores

if __name__ == '__main__':
    root = Path('outputs/mind_large_bert_stable/seed42/official_test_epoch10/full_dev_audit')
    baseline = json.loads((root / 'rank_metrics.json').read_text())['groups']
    dev = Path('/opt/mind-ip2-storage/data/MIND_large/test')
    filename = Path('outputs/competition_adaptation/train_ctr_prior.json')
    with (dev / 'news.tsv').open() as handle:
        metadata = {fields[0]: (fields[1], fields[2])
                    for fields in csv.reader(handle, delimiter='\t', quoting=csv.QUOTE_NONE)}
    strengths = [20, 100, 500]
    priors = [ColdStartPrior(filename, strength) for strength in strengths]
    totals = np.zeros((len(priors), 4))
    count = 0
    with (dev / 'behaviors.tsv').open() as handle:
        for line in handle:
            fields = line.rstrip('\r\n').split('\t')
            if fields[3].strip():
                continue
            candidates = [item.rsplit('-', 1) for item in fields[4].split()]
            labels = [int(label) for _, label in candidates]
            for index, prior in enumerate(priors):
                scores = [prior.score(nid, *metadata[nid]) for nid, _ in candidates]
                totals[index] += score_ranks(labels, ranks_from_scores(scores))
            count += 1
    results = []
    keys = ['auc', 'mrr', 'ndcg5', 'ndcg10']
    for strength, total in zip(strengths, totals):
        cold = dict(zip(keys, (total / count).tolist()))
        all_metrics = {key: (baseline['all'][key] * baseline['all']['impressions']
                            - baseline['history_empty'][key] * count + total[i]) / baseline['all']['impressions']
                       for i, key in enumerate(keys)}
        results.append(dict(article_strength=strength, cold_dev=cold, full_dev=all_metrics))
    best = max(results, key=lambda row: row['full_dev']['auc'])
    result = dict(labels_used_to_build_prior='train only', selection='full dev AUC',
                  baseline_full_dev=baseline['all'], cold_impressions=count, trials=results,
                  selected=best, enabled=bool(best['full_dev']['auc'] > baseline['all']['auc']))
    Path('outputs/competition_adaptation/cold_prior_validation.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
