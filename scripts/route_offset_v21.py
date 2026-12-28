"""Test residual calibration under a shift from familiar to new articles."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.train_offset_v21 import V21,load,cold14,V16,digest
from scripts.benchmark_v17 import baseline,measure,unrefreshed
from scripts.select_kernel_v18 import select

def variants(raw,w,cold):
    # V16 scope. On familiar wide lists compare zero against a linear conditional estimate.
    new=np.repeat(cold,w)
    use=np.repeat((w<=40)|cold,w)
    short=.25*raw[:,5]
    for wide in (0.,.25*raw[:,3]):
        warm=np.where(use,short,wide)
        yield warm
        yield np.where(new,.5*raw[:,5],warm)
        yield np.where(new,.5*raw[:,4],warm)

def check():
    res={}
    for day in [14,15]:
        ctx,p,y,w,cold,z,d,update=baseline(day)
        if day==14:
            rows,cold=cold14()
            np.testing.assert_array_equal(ctx,load('train','ctx')[rows])
        raw=np.load(V21/f'pred_{day}.npy',mmap_mode='r')
        preds=list(variants(raw,w,cold))
        res[str(day)]=measure(str(day),ctx,p,y,w,cold,z,preds)
        if day==14:
            val=ctx[:,2]%86400>=17*3600
            mask=np.repeat(val,w)
            late=np.load(V16/'late.npy')+update[mask]
            res['late']=measure('late',ctx[val],np.r_[0,w[val].cumsum()],y[mask],w[val],cold[val],late,[x[mask] for x in preds])
        else:
            res['original']=measure('original',ctx,p,y,w,cold,unrefreshed(w,cold)+d,preds)
    (V21/'routed.json').write_text(json.dumps(res,indent=2))
    i=select(res)
    if i is not None:
        keys=[V21/'model.pt',V21/'routed.json',V16.parent/'v16_selected/selection.json',Path(__file__),
              Path('scripts/train_offset_v21.py'),Path('scripts/control_v21.py'),Path('scripts/features_v21.py'),
              Path('scripts/day13_v21.py'),Path('src/slate_kernel_v18.cpp'),Path('src/resize_v19.cpp'),Path('src/hazard_v20.cpp')]
        cfg=dict(index=i,dev=res['15'][i]['scores'],sha={str(k):digest(k) for k in keys})
        print('Selected',i,cfg['dev'])
        (V21/'routed_choice.json').write_text(json.dumps(cfg,indent=2))
if __name__=='__main__':check()
