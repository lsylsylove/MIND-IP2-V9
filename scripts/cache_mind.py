"""Compact raw MIND data for full-impression training. Preserve original row order."""
import argparse
from array import array
import json
from pathlib import Path
import numpy as np

ROOT = Path('/opt/mind-ip2-storage/data/MIND_large')
OUT = Path('outputs/rerank/cache')


def build(source, target, labeled, width=100):
    target.mkdir(parents=True, exist_ok=True)
    meta = target / 'manifest.json'
    if meta.exists():
        raise FileExistsError(meta)
    with source.open('rb') as f:
        n = sum(1 for _ in f)
    hist = np.zeros((n, width), dtype=np.int32)
    offsets = np.zeros(n+1, dtype=np.int64)
    context = np.zeros((n, 4), dtype=np.int32)
    candidates, labels = array('i'), array('b')
    with source.open('rb') as f:
        for j, line in enumerate(f):
            imp, uid, timestamp, history, items = line.rstrip(b'\r\n').split(b'\t')
            date, clock, ap = timestamp.split()
            hour, minute, second = map(int, clock.split(b':'))
            day = int(date.split(b'/')[1])
            time = day*86400 + (hour%12 + 12*(ap == b'PM'))*3600 + minute*60 + second
            prev = history.split()
            context[j] = (int(imp), int(uid[1:]), time, len(prev))
            if prev:
                values = [int(x[1:]) for x in prev[-width:]]
                hist[j, -len(values):] = values
            ids = items.split()
            if labeled:
                if not all(x[-2:] in (b'-0',b'-1') for x in ids):
                    raise ValueError('Missing label')
                candidates.extend([int(x[1:-2]) for x in ids])
                labels.extend([x[-1]-48 for x in ids])
            else:
                candidates.extend([int(x[1:]) for x in ids])
            offsets[j+1] = len(candidates)
    for name, data in [('hist', hist), ('ctx', context), ('ptr', offsets),
                       ('cand', np.frombuffer(candidates, np.int32))]:
        np.save(target/(name+'.npy'), data)
    if labeled:
        np.save(target/'labels.npy', np.frombuffer(labels, np.int8))
    report = dict(source=str(source.resolve()), impressions=n, candidates=len(candidates),
                  history_width=width, labeled=labeled, days=np.unique(context[:,2]//86400).tolist())
    meta.write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('split', choices=['train','test','official_test'])
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    build(args.root/args.split/'behaviors.tsv', args.out/args.split, args.split!='official_test')
