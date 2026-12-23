"""Estimate the size of a transfer-safe personalization update on day 14."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_v9 import V9, Benchmark, SELECTED as V8, load
from scripts.profiles_v9 import digest

SELECTED=V9.parent/'v9_selected'

def adjust(base,multi,x,weights,cap=.5):
    if x.shape!=(len(base),18) or multi.shape!=base.shape or len(weights)!=18:
        raise ValueError('Inconsistent number of candidates or features')
    z=base.copy()
    for i in range(0,len(z),1000000):
        sl=slice(i,i+1000000)
        d=np.zeros_like(z[sl])
        for j in np.flatnonzero(weights):
            d+=np.float32(weights[j])*x[sl,j].astype('f')
        d[~multi[sl]]=0
        z[sl]+=np.clip(d,-cap,cap)
    if not np.isfinite(z).all():raise ValueError('Invalid personalization')
    return z

def proposals():
    for name,coeff in [('text',{2:1.}),('smoothed',{1:17.5}),('blend',{2:.6,8:.10,14:.32}),
                       ('combined',{2:.45,1:6.,8:.07,14:.12})]:
        for alpha in [.18,.30,.42,.54,.70,.90]:
            yield dict(name=name,alpha=alpha,weights=[alpha*coeff.get(j,0.) for j in range(18)])

def run():
    b=Benchmark(True)
    x=np.load(V9/'response_train.npy',mmap_mode='r')[b.valid]
    runs=[]
    for opt in proposals():
        score=adjust(b.base,b.multi,x,opt['weights'])
        m=b.measure(score)
        print('Transfer',opt['name'],opt['alpha'],m['delta'],m['cold'],m['wide'],flush=True)
        runs.append(dict(**opt,temporal=m))
    (V9/'transfer.json').write_text(json.dumps(runs,indent=2))
    del b,x
    b=Benchmark(False)
    x=np.load(V9/'response_test.npy',mmap_mode='r')
    for opt in runs:
        score=adjust(b.base,b.multi,x,opt['weights'])
        m=b.measure(score,True)
        print('Dev',opt['name'],opt['alpha'],m['delta'],m['cold'],m['wide'],m['mrr'],flush=True)
        opt.update(m)
    (V9/'options.json').write_text(json.dumps(runs,indent=2))

if __name__=='__main__':run()
