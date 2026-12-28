"""Test interest increments with aligned original, refreshed and late history controls."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.compare_v24 import time_ref,apply,V24,V22,R,measure,metrics,digest,select
from scripts.interest_v25 import V25,query
from scripts.train_interest_v25 import V9
ALPHA=(.2,.45,.75)
def reference(day):
    ctx,p,y,w,cold,z,_=time_ref(day)
    choice=json.loads((V24/'choice.json').read_text())
    if day==14:
        reader=np.load(V22/'pred_14.npy',mmap_mode='r')[:,0]
        z+=apply(reader,0.,0.,w,choice['cfg'])
    else:
        z=np.load(V24/'candidate_test.npy')
    ref=json.loads((V24/'grid.json').read_text())[str(day)][choice['index']]
    np.testing.assert_allclose(metrics(p,y,z).mean(0),ref['scores'],rtol=0,atol=1.e-10)
    return ctx,p,y,w,cold,z

def latebase():
    choice=json.loads((V24/'choice.json').read_text())
    with np.load(V24/'late.npz') as d:
        z=d['base']+apply(d['reader'],d['people'],d['cond'],np.diff(d['ptr']),choice['cfg'])
        ref=json.loads((V24/'grid.json').read_text())['late'][choice['index']]
        np.testing.assert_allclose(metrics(d['ptr'],d['y'],z).mean(0),ref['scores'],rtol=0,atol=1.e-10)
    return z
def refresh(z):
    _,_,_,pos=query(14)
    root=R/'v13/holdout/run7941'
    return z+(np.load(root/'start14.npy')-np.load(R/'v6/early.npy',mmap_mode='r')[pos])

def check():
    res={}
    for day in (14,15):
        ctx,p,y,w,cold,z=reference(day)
        a=np.load(V25/f'pred_{day}.npy',mmap_mode='r')
        m=np.repeat(w>2,w)
        preds=[]
        for k in range(6):
            for alpha in ALPHA:
                v=np.zeros_like(z)
                v[m]=alpha*a[:,k]
                preds.append(v)
        res[str(day)]=measure(str(day),ctx,p,y,w,cold,z,preds)
        if day==14:
            late=ctx[:,2]%86400>=17*3600
            mask=np.repeat(late,w)
            res['late']=measure('late',ctx[late],np.r_[0,w[late].cumsum()],y[mask],w[late],cold[late],latebase(),[d[mask] for d in preds])
            res['refreshed14']=measure('refreshed14',ctx,p,y,w,cold,refresh(z),preds)
        else:res['original']=measure('original',ctx,p,y,w,cold,z-np.load(R/'v12/updated_history_delta.npy'),preds)
    (V25/'grid.json').write_text(json.dumps(res,indent=2))
    j=select(res)
    if j is not None and res['refreshed14'][j]['all']['ci95'][0]>0:
        keys=[V25/'interest.pt',V25/'grid.json',V24/'choice.json',V25/'lexical.json',Path(__file__),Path('scripts/interest_v25.py'),Path('scripts/train_interest_v25.py')]
        choice=dict(index=j,column=j//3,alpha=ALPHA[j%3],dev=res['15'][j]['scores'],sha={str(k):digest(k) for k in keys})
        (V25/'choice.json').write_text(json.dumps(choice,indent=2))
        print('Selected',j,choice['dev'])
if __name__=='__main__':check()
