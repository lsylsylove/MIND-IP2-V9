"""Evaluate a frozen post-V16 update with the same history and time controls."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.probe_v17 import reference,V17,V16,V15,load,metrics
from scripts.select_response_v15 import measure,unrefreshed

def baseline(day):
    ctx,p,y,w,cold,base,history=reference(day)
    pred=np.load(V16/f'pred_{day}.npy',mmap_mode='r')[:,1]
    update=np.where(np.repeat((w<=40)|cold,w),.4*pred,0.)
    z=base+update
    if day==15:np.testing.assert_array_equal(z,np.load(V16/'candidate_test.npy'))
    return ctx,p,y,w,cold,z,history+update,update

def check(build,name):
    res={}
    for day in [14,15]:
        ctx,p,y,w,cold,z,d,update=baseline(day)
        split='train' if day==14 else 'test'
        orig_w=np.diff(load(split,'ptr'))
        sel=(load(split,'ctx')[:,2]//86400==day)&(orig_w>2 if day==14 else orig_w>=2)
        ix=np.flatnonzero(np.repeat(sel,orig_w))
        preds=build(split,ix,w,cold)
        for a in preds:
            assert a.shape==z.shape and np.isfinite(a).all() and np.all(a[np.repeat(w<=2,w)]==0)
        res[str(day)]=measure(str(day),ctx,p,y,w,cold,z,preds)
        if day==14:
            val=ctx[:,2]%86400>=17*3600
            mask=np.repeat(val,w)
            late=np.load(V16/'late.npy')+update[mask]
            res['late']=measure('late',ctx[val],np.r_[0,w[val].cumsum()],y[mask],w[val],cold[val],late,[x[mask] for x in preds])
        else:
            res['original']=measure('original',ctx,p,y,w,cold,unrefreshed(w,cold)+d,preds)
    (V17/f'{name}.json').write_text(json.dumps(res,indent=2))
    return res
