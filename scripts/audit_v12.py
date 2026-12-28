"""Measure incremental changes over refreshed V11 and verify the V12 release."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_v10 import top
from scripts.check_v8_submission import inspect
from scripts.compare_transfer import change
from scripts.metrics_v10 import metrics
from scripts.select_v12 import SELECTED, V11, V12, digest, load, cold_rows


def audit(split):
    dev = split == 'test'
    tag = 'recheck' if dev else split
    ptr, c, ctx = [load(split, key) for key in ['ptr', 'cand', 'ctx']]
    w = np.diff(ptr)
    cold = cold_rows(c, ptr, 15)
    old, new = [np.load(f/tag/'scores.npy', mmap_mode='r') for f in (V11, SELECTED)]
    assert len(old) == len(new) == ptr[-1]
    assert np.isfinite(new).all()
    excluded = np.repeat(w <= 2, w)
    np.testing.assert_array_equal(old[excluded], new[excluded])
    changed = top(ptr, old) != top(ptr, new)
    if dev:
        y = load(split, 'labels')
        prior, updated = metrics(ptr, y, old), metrics(ptr, y, new)
        for root, m in ((V11, prior), (SELECTED, updated)):
            recorded = json.loads((root/tag/'report.json').read_text())['dev']
            np.testing.assert_allclose(m.mean(0), [recorded[k] for k in ('auc','mrr','ndcg5','ndcg10')],
                                       atol=1e-10, rtol=0)
        refreshed = old + np.load(V12/'updated_history_delta.npy')
        control = metrics(ptr, y, refreshed)
        incremental = updated[:, 0] - control[:, 0]
        expected = json.loads((SELECTED/'selection.json').read_text())['refreshed']['delta']
        np.testing.assert_allclose(incremental.mean(), expected, atol=1e-10, rtol=0)
    day = ctx[:, 2]//86400
    groups = [('all', w >= 1), ('pairs', w == 2), ('cold_larger', cold & (w > 2)),
              ('warm_larger', (~cold) & (w > 2)), ('long', w > 40),
              ('no_history', ctx[:, 3] == 0), ('history_20_plus', ctx[:, 3] >= 20)]
    groups.extend((f'day_{d}', day == d) for d in np.unique(day))
    if dev:
        groups.extend((f'hour_{h}', ctx[:, 2] % 86400//3600 == h) for h in range(24))
    result = {}
    for k, mask in groups:
        if not mask.any():
            continue
        row = dict(rows=int(mask.sum()), top1_changed=float(changed[mask].mean()),
                   cold_fraction=float(cold[mask].mean()))
        if dev:
            row.update(auc=updated[mask, 0].mean(), original=prior[mask, 0].mean(),
                       refreshed=control[mask, 0].mean(),
                       incremental=change(ctx[mask, 1], incremental[mask]))
        result[k] = row
        if not k.startswith('hour'):
            print(k, row, flush=True)
    (SELECTED/tag/'transfer_v12.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    for split in ('test', 'official_test'):
        audit(split)
    meta = inspect(Path('output/v12/prediction.zip'))
    assert meta['selection_sha256'] == digest(SELECTED/'selection.json')
    assert meta['submission_sha256'] == digest(SELECTED/'official_test/prediction.zip')
    assert meta['prediction_sha256'] == digest(SELECTED/'official_test/prediction.txt')
