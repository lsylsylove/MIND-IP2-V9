"""Evaluate reader preference after accounting for pair-level click tendencies."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.pair_interest import preceding_mean
from scripts.pair_revisit import signals, margins, combine
from scripts.compare_transfer import change
from scripts.residual_tree import ROOT, OUT, load

DEST = ROOT.parent/'v13'


def fit_personal(x, key, y, train):
    # Fixed effects are nuisance parameters in training. No learned ID intercept
    # or label count is used for another pair or at prediction time.
    _, ix = np.unique(key[train], return_inverse=True)
    one = sparse.csr_matrix((np.ones(len(ix)), (np.arange(len(ix)), ix)))
    sd = np.maximum(x[train].std(0), 1.e-5)
    a = np.clip(x/sd, -5, 5)
    m = sparse.hstack((a[train], one*30), format='csr')
    fit = LogisticRegression(C=.002, fit_intercept=False, max_iter=400, tol=1.e-7)
    fit.fit(m, y[train])
    return a @ fit.coef_[0, :a.shape[1]]


def study(cutoff=11):
    with np.load(OUT.parent/'pair_interest/data.npz') as data:
        ctx, c, x, y, names, pos = (data[k] for k in ['ctx','c','x','y','names','pos'])
    t, cand, events = signals(OUT, ['train','test'])
    np.testing.assert_array_equal(c, cand)
    np.testing.assert_array_equal(ctx[:, 2], t)
    day = t//86400
    train = day <= cutoff
    raw = margins(t, c, x, names.tolist())
    old = combine(raw, *events[1], 10.)
    with np.load(ROOT/'pair_test.npz') as data:
        np.testing.assert_array_equal(data['pos'], pos[day == 15])
        old[day == 15] = data['score']

    def feature(k, col):
        block = np.concatenate([load(s, k)[pos[mask], col].astype('d')
                                for s, mask in [('train', day < 15), ('test', day == 15)]])
        return block[:, 0] - block[:, 1]

    repeated = -feature('exposure', 14)
    omission = feature('omission', 1)
    z = old + .5*repeated + .1*omission
    key = c[:, 0].astype('int64')*1000000 + c[:, 1]
    def correct(margin):
        return (margin*(2*y-1) > 0) + .5*(margin == 0)
    ref = correct(z)
    saved = np.load(ROOT.parent/'v12_selected/recheck/scores.npy', mmap_mode='r')
    a = saved[pos[day == 15]]
    ref[day == 15] = ((a[:, 0] > a[:, 1]) | ((a[:, 0] == a[:, 1]) & (pos[day==15,0]<pos[day==15,1]))) == y[day == 15]
    assert abs(ref[day==15].mean() - .7638875086952202) < 1.e-10
    print('Baseline', [ref[day == d].mean() for d in range(12,16)], flush=True)
    results = []
    for desc, inputs in [('text', x), ('with_repeat', np.column_stack([x, repeated, feature('exposure',15)]))]:
        pref = fit_personal(inputs, key, y, train)
        avg = preceding_mean(key, t, pref[:, None], 20.)[:, 0]
        for scale in (.05, .1, .25, .5, 1., 2.):
            new = z + scale*(pref-avg)
            gain = np.where(new == 0, 0, correct(new)-ref)
            record = dict(inputs=desc, scale=scale)
            for d in range(cutoff+1, 16):
                keep = day == d
                k, inv, n = np.unique(key[keep], return_inverse=True, return_counts=True)
                diff = gain[keep]
                drop = inv != n.argmax()
                stats = change(key[keep], diff)
                stats['pair_clusters'] = stats.pop('users')
                record[str(d)] = dict(**stats, excluding_largest=diff[drop].mean())
            results.append(record)
            if desc=='text' and scale in (.05, .1):
                print(cutoff, desc, scale, [round(record[str(d)]['delta'], 6) for d in range(cutoff+1,16)], flush=True)
    (DEST/('pairs.json' if cutoff == 11 else f'pairs_{cutoff}.json')).write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    DEST.mkdir(exist_ok=True)
    for cutoff in (11, 10, 12, 13, 14):
        study(cutoff)
