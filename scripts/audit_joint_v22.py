"""Distinguish a same-day reference including the old fit from the time-separated control."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.bench_v13 import reference
from scripts.bench_v10 import Score
from scripts.route_offset_v21 import variants,baseline,cold14
from scripts.review_v22 import R,V22,metrics,change

def test():
    b=reference(14)
    v9=Score(True)
    ctx,p,y,w,legacy,_,_,u=baseline(14)
    np.testing.assert_array_equal(ctx,b.ctx)
    rows,cold=cold14()
    x=np.load(R/'v21/pred_14.npy',mmap_mode='r')
    inc=list(variants(x,w,cold))[3]
    orig=np.load(R/'v16/late.npy')+u[b.mask]+inc[b.mask]
    ref=metrics(b.ptr,b.labels,orig)
    expected=json.loads((R/'v21/routed.json').read_text())['late'][3]['scores']
    np.testing.assert_allclose(ref.mean(0),expected,atol=1.e-10,rtol=0)
    direct,known,_=np.load(V22/'fixed_14.npy',mmap_mode='r')[b.mask].T
    old=b.base-(v9.base[b.mask]+np.load(R/'v12/temporal_delta.npy'))-direct+.15*known
    pred=np.load(V22/'pred_14.npy',mmap_mode='r')[b.mask,0]
    wide=w[b.val]>40
    new=orig+np.where(np.repeat(wide,w[b.val]),.35*pred-old,0.)
    d=metrics(b.ptr,b.labels,new)-ref
    out=dict(v21=ref.mean(0).tolist(),v22=(ref+d).mean(0).tolist(),
             all=change(ctx[b.val,1],d[:,0]),wide=change(ctx[b.val,1][wide],d[wide,0]))
    print(out,flush=True)
    np.save(V22/'matched_late.npy',new)
    (V22/'matched_late.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':test()
