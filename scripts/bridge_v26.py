"""Compare approximate V9 and V26 on the same day-14 backbone and histories."""
import json
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.check_v26 import V26, reference, refresh
from scripts.review_v22 import V22, R, load, get, change, metrics
from scripts.select_v10 import cold_rows
from scripts.transfer_pairs_v16 import groups


def compare():
    ctx, p, y, w, new, proxy = reference(14)
    assert (w > 2).all() and new.sum() == 385270
    direct, known, prior = np.load(V22 / 'fixed_14.npy', mmap_mode='r').T
    v9 = refresh(np.load(R / 'v13/holdout/base14.npy') + prior + known)
    cfg = json.loads((V26 / 'choice.json').read_text())
    local = cfg['alpha'] * np.load(V26 / 'pred_14.npy', mmap_mode='r')[:, cfg['column']]
    conditional = np.load(V26 / 'shifted_v10_delta.npy')
    v26 = refresh(proxy) + local + conditional
    old = metrics(p, y, v9)
    result = {}
    tc, tp, ta = [load('official_test', k) for k in ('ctx', 'ptr', 'cand')]
    tw = np.diff(tp)
    target = cold_rows(ta, tp, 15) & (tw > 2)
    test = np.bincount(groups(tw[target], tc[target]), minlength=120)
    bins = groups(w[new], ctx[new])
    counts = np.bincount(bins, minlength=120)
    supported = counts >= 100
    weights = (test / np.maximum(1, counts) * supported)[bins]
    for name, z in [('direct', v9 + direct), ('conditional', v9 + direct + conditional), ('combined', v26)]:
        m = metrics(p, y, z)
        diff = m[:, 0] - old[:, 0]
        info = {'reference': old.mean(0).tolist(), 'proxy': m.mean(0).tolist(),
                'weighted': float(np.average(diff[new], weights=weights)),
                'covered': int(test[supported].sum()), 'target': int(target.sum()),
                'by_half_hour': change(ctx[new, 2] // 1800, diff[new])}
        late = ctx[:, 2] % 86400 >= 17 * 3600
        for tag, mask in [('all', w > 2), ('new', new), ('wide_new', new & (w > 40)),
                          ('evening_new', new & late), ('evening_wide_new', new & late & (w > 40)),
                          ('short_new', new & (w <= 10)), ('other', ~new)]:
            info[tag] = change(ctx[mask, 1], diff[mask])
        result[name] = info
        print(name, 'weighted', info['weighted'], 'new', info['new'], 'wide', info['wide_new']['delta'])
    # No reader correction for users with no training exposure or for lists of size <=2.
    cnt = np.bincount(load('train', 'ctx')[:, 1], minlength=int(tc[:, 1].max()) + 1)[tc[:, 1]]
    keep = (cnt == 0) | (tw <= 2)
    ix = np.repeat(keep, tw)
    np.testing.assert_array_equal(get(26, 'official_test')[ix], get(24, 'official_test')[ix])
    result['test_unchanged'] = dict(rows=int(keep.sum()), candidates=int(ix.sum()),
                                    absent_nonpair=int(((cnt == 0) & (tw > 2)).sum()))
    (V26 / 'bridge.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    compare()
