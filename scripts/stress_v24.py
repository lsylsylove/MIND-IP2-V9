"""What if the alternative branches had been applied to the same labeled dev rows?"""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.review_v22 import R,V22,get,reroute,load,metrics,change
from scripts.compare_v24 import V24,apply
def run():
    p,y,ctx=[load('test',k) for k in ('ptr','labels','ctx')]
    w=np.diff(p)
    mask=np.repeat(w>2,w)
    reader=np.load(V22/'pred_15.npy',mmap_mode='r')[:,0]
    direct,known,_=np.load(V22/'fixed_15.npy',mmap_mode='r').T
    cfg=json.loads((V24/'choice.json').read_text())['cfg']
    history=np.load(R/'v12/updated_history_delta.npy')
    result={}
    for name,s in reroute():
        # Reconstruct the actual pipeline using original floating-point order.
        z=s[21].copy()
        original=get(10)[mask]+history[mask] if name=='actual' else s[10][mask]
        people=s[12][mask]-original+.15*known
        cond=s[10][mask]-s[9][mask]-direct
        z[mask]+=apply(reader,people,cond,w[w>2],cfg)
        if name=='actual':np.testing.assert_array_equal(z,get(24))
        a=metrics(p,y,s[9])
        b=metrics(p,y,s[21])
        c=metrics(p,y,z)
        result[name]=dict(v9=a.mean(0).tolist(),v21=b.mean(0).tolist(),v24=c.mean(0).tolist(),
                          delta=change(ctx[:,1],c[:,0]-b[:,0]))
        print(name,result[name],flush=True)
    (V24/'stress.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run()
