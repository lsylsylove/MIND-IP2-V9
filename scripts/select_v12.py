"""Compare against history-refreshed V11 as well as the original frozen ensemble."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.fit_v12 import correction,baseline,V12,V9,digest,metrics,feedback,SELECTED as V11
from scripts.temporal_v12 import histories,change
from scripts.select_v10 import cold_rows
from scripts.residual_tree import load
SELECTED=V12.parent/'v12_selected'

def personal(split):
    return feedback(np.load(V9/f'known_{split}.npy',mmap_mode='r'),json.loads((V9/'feedback.json').read_text())['coefs'])

def adjust(raw,personal_weight,known,profile,cold,normal,novel):
    if not (raw.shape==known.shape==profile.shape==cold.shape) or cold.dtype!=np.bool_:raise ValueError('Candidate mismatch')
    if not 0<=personal_weight<=1 or not 0<=normal<=1 or not 0<=novel<=1:raise ValueError('Invalid coefficient')
    d=profile*np.float32(normal)
    d[cold]=profile[cold]*np.float32(novel)
    return raw+np.float32(personal_weight-1.)*known+np.clip(d,-.5,.5)

def study(day):
    b=baseline(day)
    src='temporal_delta.npy' if day==14 else 'updated_history_delta.npy'
    refreshed=b.base+np.load(V12/src)
    control=metrics(b.ptr,b.labels,refreshed)
    x=correction(day,json.loads((V12/'linear.json').read_text()))[b.sub]
    known=personal(b.split)[b.mask][b.loc]
    w=np.diff(b.ptr)
    cold=b.cold[b.val]
    cold_a=np.repeat(cold,w)[b.loc]
    uid=b.ctx[b.val,1]
    out=[]
    for feedback_weight in (.5,.65,.75,.85,1.):
        for normal,novel in [(0.,0.),(.25,.25),(.25,.50),(.25,.75),(.5,.5),(.5,.75)]:
            z=refreshed.copy()
            z[b.loc]=adjust(z[b.loc],feedback_weight,known,x,cold_a,normal,novel)
            m=metrics(b.ptr,b.labels,z)
            d=m[:,0]-control[:,0]
            r=dict(personal=feedback_weight,normal=normal,novel=novel,**dict(zip(['auc','mrr','ndcg5','ndcg10'],m.mean(0))),
                   **change(uid,m[:,0]-b.ref[:,0]),refreshed=change(uid,d),cold=d[cold&(w>2)].mean(),wide=d[w>40].mean(),
                   gains=(m-b.ref).mean(0).tolist(),net=(m-control).mean(0).tolist())
            out.append(r)
            print(day,feedback_weight,normal,novel,*(round(a,7) for a in [r['auc'],r['delta'],r['refreshed']['delta'],r['cold'],r['wide']]),flush=True)
    (V12/f'choices_{day}.json').write_text(json.dumps(out,indent=2))

def choose():
    t,d=[json.loads((V12/f'choices_{day}.json').read_text()) for day in (14,15)]
    assert len(t)==len(d)==30
    options=[]
    for a,b in zip(t,d):
        assert all(a[k]==b[k] for k in ('normal','novel','personal'))
        if all(min(r['gains']+[r['refreshed']['delta'],r['wide'],r['ci95'][0]])>0 for r in (a,b)):
            options.append(dict(**b,proxy=a))
    # Conservative choice: maximize the weaker incremental change, after removing the gain
    # due solely to refreshing an older snapshot, with the two periods compared separately.
    return max(options,key=lambda r:min(r['refreshed']['delta'],r['proxy']['refreshed']['delta']))

if __name__=='__main__':
    for d in [14,15]:study(d)
    print('choice',choose(),flush=True)
