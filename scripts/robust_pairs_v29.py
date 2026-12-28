"""Inspect a frozen pair rule under a highly skewed distribution of article-pair sizes."""
import sys,json
import numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.route_v29 import V29,apply,change,digest

def resample(key,delta,eligible,seed,draws=20000):
    # Cluster bootstrap for a ratio of totals. Each draw keeps the paired cases together.
    key,delta,eligible=map(np.asarray,(key,delta,eligible))
    _,inv,count=np.unique(key,return_inverse=True,return_counts=True)
    total=np.bincount(inv,weights=delta)
    rng=np.random.default_rng(seed)
    sampled=[]
    for start in range(0,draws,250):
        ix=rng.integers(0,len(count),size=(min(250,draws-start),len(count)))
        sampled.append(total[ix].sum(1)/count[ix].sum(1))
    boots=np.concatenate(sampled)
    largest=int(count.argmax())
    active=change(key[eligible],delta[eligible])
    return dict(pairs=len(count),rows=len(key),eligible=active,net=float(delta.sum()),largest=int(count[largest]),
        largest_net=float(total[largest]),excluding_largest=float((total.sum()-total[largest])/(len(key)-count[largest])),
        worst_leave_one_out=float(((total.sum()-total)/(len(key)-count)).min()),
        bootstrap95=np.percentile(boots,[2.5,97.5]).tolist(),draws=len(boots))

def run():
    data=dict(np.load(V29/'review.npz'))
    cfg=json.loads((V29/'checks.json').read_text())['choice']
    z=apply(data['base'],data['prior'],data['n'],cfg)
    mask=data['n']<cfg['limit']
    days=data['ctx'][:,2]//86400
    delta=np.where(z==0,0,((2*data['y']-1)*z>0)-data['ref'])
    assert not delta[~mask].any()
    results={}
    for d in [12,13,14,15]:
        keep=days==d
        m=resample(data['key'][keep],delta[keep],mask[keep],2900+d)
        results[str(d)]=m
        print(d,'eligible',m['eligible']['delta'],m['eligible']['ci95'],'bootstrap',m['bootstrap95'],'minimum',m['worst_leave_one_out'],flush=True)
    (V29/'robust.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':run()
