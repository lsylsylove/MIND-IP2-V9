"""Give an early neural margin more influence when little is known about a pair."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.pair_review_v29 import V29,ROOT,WARM,V14,load,support,get,change
from scripts.stage_submission import digest
from scripts.metrics_v10 import metrics

def apply(base,prior,n,config):
    if len(base)!=len(n) or len(n)!=len(prior) or np.any(n<0) or not np.isfinite(prior).all():
        raise ValueError('Inconsistent pair predictions')
    scale=config['strength']
    lam=(10./(10.+n))**config['decay']
    use=n<config['limit']
    z=base+scale*lam*prior
    return np.where(use & (z!=0),z,base)

def quality(data,z,mask):
    a=data['ref']
    wins=z*(2*data['y']-1)
    delta=np.where(z==0,0,(wins>0)-a)[mask]
    return dict(reference=float(a[mask].mean()),score=float((a[mask]+delta).mean()),
                net=float(delta.sum()),by_pair=change(data['key'][mask],delta),
                by_reader=change(data['ctx'][mask,1],delta))

def choose():
    data=dict(np.load(V29/'review.npz'))
    day=data['ctx'][:,2]//86400
    def evaluate(cfg):
        return apply(data['base'],data['prior'],data['n'],cfg)
    grid=[]
    for limit in (5,10,25,50):
        for decay in (0,1):
            for strength in (.05,.1,.2,.4,.8):
                cfg=dict(strength=strength,decay=decay,limit=limit)
                z=evaluate(cfg)
                results=[quality(data,z,day==d) for d in (12,13)]
                score=min(r['by_pair']['ci95'][0] for r in results)
                grid.append(dict(cfg=cfg,score=score,fit=results))
    pick=max(grid,key=lambda r:r['score'])
    z=evaluate(pick['cfg'])
    chk={str(d):quality(data,z,day==d) for d in (12,13,14,15)}
    for d,r in chk.items():
        print(d,r['reference'],r['score'],r['net'],r['by_pair']['ci95'],flush=True)
    print('Fit',pick['cfg'],pick['score'],flush=True)
    accept=pick['score']>0 and all(min(chk[d][k]['ci95'][0] for k in ('by_pair','by_reader'))>0 for d in ('14','15'))
    out=dict(grid=grid,choice=pick['cfg'],held_out=chk,passed=bool(accept))
    (V29/'checks.json').write_text(json.dumps(out,indent=2))
    if accept:
        files=[V29/'review.npz',V29/'checks.json',ROOT.parent/'v27_selected/selection.json',ROOT/'early.json',
               Path('scripts/pair_review_v29.py'),Path(__file__),WARM/'best.pth',WARM/'dev.npy']
        (V29/'choice.json').write_text(json.dumps(dict(cfg=pick['cfg'],sha={str(k):digest(k) for k in files}),indent=2))
    print('Pass',accept,flush=True)

if __name__=='__main__':choose()
