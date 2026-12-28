"""Recreate V12 on two labeled periods and test alternative article updates."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.select_v12 import baseline, adjust, personal, correction, SELECTED as V12S, V12, digest
from scripts.fit_v12 import both, restore, infer, SEEDS, adjustment, SELECTED as V11S
from scripts.metrics_v10 import metrics
from scripts.retention_v13 import V13,load
from scripts.residual_tree import sample

def reference(day,train=False):
    b=baseline(day)
    chosen=json.loads((V12S/'selection.json').read_text())
    if day==14:
        delta=np.load(V12/'temporal_delta.npy')
        known=personal('train')
        profile=correction(14,json.loads((V12/'linear.json').read_text()))
        cold=np.repeat(b.cold,b.w)
        if train:
            raw=both(b)
            cfg=json.loads((V11S/'selection.json').read_text())
            score=sum(infer(restore(s),raw) for s in SEEDS)/len(SEEDS)
            z=b.z+adjustment(score,cold,cfg['normal'],cfg['novel'])
            np.testing.assert_array_equal(z[b.mask],b.base)
            b.z=adjust(z,chosen['personal'],known,profile,cold,chosen['normal'],chosen['novel'])
        b.base=adjust(b.base+delta,chosen['personal'],known[b.mask],profile[b.mask],cold[b.mask],
                      chosen['normal'],chosen['novel'])
        chosen=chosen['proxy']
    else:b.base=np.load(V12S/'recheck/scores.npy')
    b.ref=metrics(b.ptr,b.labels,b.base)
    np.testing.assert_allclose(b.ref.mean(0),[chosen[k] for k in ('auc','mrr','ndcg5','ndcg10')],atol=1.e-10,rtol=0)
    print('V12 reference',day,b.ref.mean(0),flush=True)
    return b

def updates(day):
    return np.load(V13/f'updates_{day}.npy',mmap_mode='r')

def study():
    for d in (14,15):
        b=reference(d)
        x=updates(d)[b.sub].T.copy()
        results=[]
        for j in (0,2,3,5,6,7,8,9,10,11,16,18,21,22,24,25):
            a=x[j].astype('f')
            if d==14 and j==0:scale=.045/np.maximum(updates(d)[::59].astype('f').std(0),.001)
            for sign in (1,-1):
                alpha=float(scale[j]*sign)
                r=b.measure(np.clip(alpha*a,-.6,.6))
                print(d,j,sign,*(round(r[k],7) for k in ('delta','cold','wide','late')),flush=True)
                results.append(dict(j=j,alpha=alpha,**r))
        (V13/f'diagnostic_{d}.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':study()
