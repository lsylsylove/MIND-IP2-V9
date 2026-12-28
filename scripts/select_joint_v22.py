"""Compare joint refitting against the V21 archive and against a past-only reference."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.review_v22 import R,V22,get,load,change,metrics
from scripts.route_offset_v21 import V21,digest,cold14,baseline,measure,variants
from scripts.select_kernel_v18 import select

def reference(day):
    ctx,p,y,w,cold,z,_,upd=baseline(day)
    idx=np.repeat(w>2,w)
    f=np.load(V22/f'fixed_{day}.npy',mmap_mode='r')
    direct,known,prior=f.T
    if day==14:
        rows,cold=cold14()
        np.testing.assert_array_equal(ctx,load('train','ctx')[rows])
        raw=np.load(V21/'pred_14.npy',mmap_mode='r')
        z+=list(variants(raw,w,cold))[3]
        matched=json.loads((V21/'routed.json').read_text())['14'][3]
        np.testing.assert_allclose(metrics(p,y,z).mean(0),matched['scores'],rtol=0,atol=1.e-10)
        z+=direct+.85*known+prior
        return ctx,p,y,w,cold,z,np.zeros_like(z)
    np.testing.assert_array_equal(direct,np.clip(.24*np.load(R/'v10/replayed_test.npy',mmap_mode='r')[2,idx],-.6,.6))
    z=get(21)
    old=np.zeros_like(z)
    history=np.load(R/'v12/updated_history_delta.npy')
    old[idx]=(get(12)[idx]-(get(9)[idx]+history[idx]))-direct+.15*known
    return ctx,p,y,w,cold,z,old

def candidates(x):
    reader,slate,lr,ls,full=x.T
    for a in (reader,lr,reader+slate,lr+ls,.5*(reader+lr)+.25*(slate+ls),reader+full):
        for scale in (.35,.65,1.):yield np.clip(a*scale,-.65,.65)
def check():
    res={}
    for day in (14,15):
        ctx,p,y,w,cold,z,old=reference(day)
        mask=np.repeat(w>2,w)
        a=np.load(V22/f'pred_{day}.npy',mmap_mode='r')
        preds=[]
        for raw in candidates(a):
            val=np.zeros_like(z)
            val[mask]=raw-old[mask]
            preds.append(val)
        res[str(day)]=measure(str(day),ctx,p,y,w,cold,z,preds)
        if day==14:
            late=ctx[:,2]%86400>=17*3600
            sub=np.repeat(late,w)
            res['late']=measure('late',ctx[late],np.r_[0,w[late].cumsum()],y[sub],w[late],cold[late],z[sub],[v[sub] for v in preds])
        else:
            res['original']=measure('original',ctx,p,y,w,cold,z-np.load(R/'v12/updated_history_delta.npy'),preds)
    (V22/'grid.json').write_text(json.dumps(res,indent=2))
    j=select(res)
    if j is not None:
        keys=[V22/'grid.json',V22/'joint.pt',V21.parent/'v21_selected/selection.json',Path(__file__),Path('scripts/unify_v22.py'),Path('scripts/evidence_v22.py')]
        choice=dict(index=j,dev=res['15'][j]['scores'],sha={str(k):digest(k) for k in keys})
        (V22/'choice.json').write_text(json.dumps(choice,indent=2))
        print('Selected',j,choice['dev'])
if __name__=='__main__':check()
