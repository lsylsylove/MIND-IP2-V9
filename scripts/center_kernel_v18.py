"""Separate matched-list specificity from article-level corrections already in V16."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.center_response_v16 import center
from scripts.rank_kernel_v18 import V18,load,digest,check
from scripts.select_kernel_v18 import select

def variants(raw,a,w):
    width=np.repeat(w,w)
    for i in (0,2,3,4,6,7):
        yield .4*a[:,i]
    # Preserve V16 on long lists as a direct control.
    for i in (0,2,3):
        yield np.where(width<=40,.4*raw[:,i],0.)
    # On shorter lists the conditional network gave the most consistent improvements.
    for i in (0,2,3,4,6,7):
        yield np.where(width<=40,.4*raw[:,3],.4*a[:,i])

def build(split,ix,w,cold):
    day=14 if split=='train' else 15
    raw=np.load(V18/f'pred_{day}.npy',mmap_mode='r')[:,:4]
    ctx=load(split,'ctx')
    if day==14:ctx=ctx[(ctx[:,2]//86400==14)&(np.diff(load(split,'ptr'))>2)]
    a=center(ctx,np.r_[0,w.cumsum()],load(split,'cand')[ix],raw)
    np.save(V18/f'center_{day}.npy',a)
    return list(variants(raw,a,w))

def run():
    res=check(build,'center_v18')
    (V18/'center.json').write_text(json.dumps(res,indent=2))
    i=select(res)
    if i is None:return
    keys=[V18/'kernel.pt',V18/'center.json',V18.parent/'v16_selected/selection.json',Path(__file__),
          Path('src/slate_kernel_v18.cpp'),Path('scripts/slate_kernel_v18.py'),Path('scripts/rank_kernel_v18.py'),
          Path('scripts/benchmark_v17.py'),Path('scripts/select_kernel_v18.py'),
          Path('src/center_response_v16.cpp'),Path('scripts/center_response_v16.py')]
    cfg=dict(index=i,study='center',dev=res['15'][i]['scores'],sha={str(k):digest(k) for k in keys})
    print('Selected',i,cfg['dev'])
    (V18/'choice.json').write_text(json.dumps(cfg,indent=2))

if __name__=='__main__':run()
