"""Freeze completed runs, compare a fixed blend grid on labeled dev, save the best configuration."""
import argparse
import json
import shutil
from contextlib import redirect_stdout
from pathlib import Path

from cache_mind import OUT
from compare_context import compare


def select(out, content, hybrid, cache):
    for run in (content,hybrid):
        if run.with_suffix('.exit').read_text().strip()!='0':
            raise ValueError(f'Training did not finish successfully for {run}')
    out.mkdir(parents=True,exist_ok=False)
    for sub,source in [('content',content),('hybrid',hybrid)]:
        (out/sub).mkdir()
        for f in ('best.pth','best.json','config.json','dev.npy'):
            shutil.copy2(source/f,out/sub/f)
    paths=[cache/'test/ip2_scores.npy',out/'content/dev.npy',out/'hybrid/dev.npy']
    weights=[[1,0,0],[0,1,0],[0,0,1],[.30,.35,.35],[.25,.25,.50],
             [.15,.25,.60],[.20,.15,.65],[.15,.35,.50],[0,.30,.70],
             [.15,0,.85],[.25,.50,.25],[0,.50,.50],[.10,.45,.45],[.10,.35,.55]]
    with (out/'blends.log').open('w') as handle,redirect_stdout(handle):
        compare(cache,paths,'cuda',weights)
    rows=[json.loads(row) for row in (out/'blends.log').read_text().splitlines()]
    best=max(rows,key=lambda x:x['auc'])
    keys=['ip2',str(out/'content'),str(out/'hybrid')]
    blend={key:w for key,w in zip(keys,best['weights']) if w>0}
    (out/'blend.json').write_text(json.dumps(blend,indent=2))
    (out/'selection.json').write_text(json.dumps(best,indent=2))
    print(best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--content',type=Path,required=True)
    p.add_argument('--hybrid',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=OUT)
    a=p.parse_args()
    select(a.out,a.content,a.hybrid,a.cache)
