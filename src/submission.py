"""Official MIND ranking format and complete, unfiltered impression traversal."""
import itertools
import json
from pathlib import Path
import zipfile

import numpy as np


def ranks_from_scores(scores):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError('Expected nonempty finite candidate scores')
    order = np.argsort(-scores, kind='stable')
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks.tolist()


def iter_impressions(filename, history_length=50, allow_labeled=False):
    # Do not drop empty/short histories, renumber ids, or reorder candidates.
    with open(filename, encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, 1):
            parts = line.rstrip('\r\n').split('\t')
            if len(parts) != 5:
                raise ValueError(f'Invalid behavior line {line_number}: expected five TSV fields')
            impression_id = parts[0]
            if not impression_id.isdecimal():
                raise ValueError(f'Invalid impression id at line {line_number}')
            candidates = parts[4].split()
            if not candidates:
                raise ValueError(f'No candidates at impression {impression_id}')
            labeled = any(item.endswith(('-0', '-1')) for item in candidates)
            if labeled and not allow_labeled:
                raise ValueError('Labeled candidates found: this is not the official hidden test split')
            if labeled:
                candidates = [item.rsplit('-', 1)[0] for item in candidates]
            history = parts[3].split()[-history_length:]
            yield impression_id, history, candidates


def validate_prediction(prediction_file, behaviors_file, allow_labeled=False):
    count = 0
    with open(prediction_file, encoding='utf-8') as predictions:
        rows = iter_impressions(behaviors_file, allow_labeled=allow_labeled)
        for prediction, row in itertools.zip_longest(predictions, rows):
            if prediction is None or row is None:
                raise ValueError('Prediction/impression line counts differ')
            impression_id, candidates = row[0], row[2]
            fields = prediction.rstrip('\r\n').split(' ', 1)
            if len(fields) != 2 or fields[0] != impression_id:
                raise ValueError(f'Impression order/id mismatch at line {count + 1}')
            ranks = json.loads(fields[1])
            if (not isinstance(ranks, list) or any(type(x) is not int for x in ranks)
                    or len(ranks) != len(candidates)
                    or sorted(ranks) != list(range(1, len(candidates) + 1))):
                raise ValueError(f'Invalid rank permutation for impression {impression_id}')
            count += 1
    return count


def pack_prediction(prediction_file, output_zip):
    with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED, allowZip64=True) as bundle:
        bundle.write(prediction_file, arcname='prediction.txt')
    with zipfile.ZipFile(output_zip) as bundle:
        if bundle.namelist() != ['prediction.txt'] or bundle.testzip() is not None:
            raise ValueError('Submission ZIP validation failed')
