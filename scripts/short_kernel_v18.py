"""Restrict the update to the short-list cohort, retaining V16 everywhere else."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.rank_kernel_v18 import V18,digest,check

def variants(raw,a,w):
    apply=np.repeat((w>=3)&(w<=10),w)
    for block in (raw,a):
        for j in (0,2,3):
            yield np.where(apply,.4*block[:,j],0.)

def build(split,ix,w,cold):
    day=14 if split=='train' else 15
    raw=np.load(V18/f'pred_{day}.npy',mmap_mode='r')
    a=np.load(V18/f'center_{day}.npy',mmap_mode='r')
    return list(variants(raw,a,w))

def run():
    res=check(build,'short_v18')
    (V18/'short.json').write_text(json.dumps(res,indent=2))
    eligible=[]
    for i in range(6):
        rows=[res[t][i] for t in ('14','15','original','late')]
        assert all(x['wide']['delta']==0 and x['medium']['delta']==0 for x in rows)
        if all(min(x['gains']+[x['cold']['delta'],x['small']['ci95'][0]])>0 for x in rows):eligible.append(i)
    print('Eligible short-list variants',eligible)
    if not eligible:return
    i=max(eligible,key=lambda i:min(res[t][i]['small']['ci95'][0] for t in ('14','15','original','late')))
    keys=[V18/'kernel.pt',V18/'short.json',V18.parent/'v16_selected/selection.json',Path(__file__),
          Path('src/slate_kernel_v18.cpp'),Path('scripts/slate_kernel_v18.py'),Path('scripts/rank_kernel_v18.py'),
          Path('scripts/benchmark_v17.py'),Path('scripts/center_kernel_v18.py'),
          Path('src/center_response_v16.cpp'),Path('scripts/center_response_v16.py')]
    cfg=dict(index=i,study='short',dev=res['15'][i]['scores'],sha={str(k):digest(k) for k in keys})
    print('Selected',i,cfg['dev'])
    (V18/'short_choice.json').write_text(json.dumps(cfg,indent=2))

if __name__=='__main__':run()
