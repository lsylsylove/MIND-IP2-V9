"""Evaluate late-day gains after aligning histories with the public test snapshot."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.bench_v13 import reference,V13,V12,metrics
from scripts.bench_v10 import Score
from scripts.compare_transfer import change

def compare():
    b=reference(14,train=True)
    prev=Score(True)
    np.testing.assert_array_equal(b.ctx,prev.ctx)
    hist=np.load(V12/'temporal_delta.npy')
    day=b.ctx[b.val]
    w=b.w[b.val]
    bins=b.cold[b.val]
    m0=metrics(b.ptr,b.labels,prev.base[b.mask]+hist)
    m1=b.ref
    diff=m1[:,0]-m0[:,0]
    checks={}
    for name,mask in [('all',w>0),('cold',bins),('cold_long',bins&(w>40)),('cold_short',bins&(w<=10)),
                      ('cold_mid',bins&(w>10)&(w<=40))]:
        checks[name]=dict(v9=m0[mask,0].mean(),v12=m1[mask,0].mean(),**change(day[mask,1],diff[mask]))
        print(name,checks[name],flush=True)
    (V13/'timecheck.json').write_text(json.dumps(checks,indent=2))
    np.savez(V13/'temporal.npz',early=b.z,late=b.base,ctx=b.ctx,p=b.p,y=b.y,cold=b.cold,val=b.val)
if __name__=='__main__':compare()
