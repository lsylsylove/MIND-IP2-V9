"""Compare saved full-model shifts at identical refreshed histories against the V12 ensemble."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.select_v12 import SELECTED,load,cold_rows,change
from scripts.metrics_v10 import metrics
V13=SELECTED.parent/'v13'

def run(name):
    root=V13/name
    ctx,p,c,y=[load('test',k) for k in ('ctx','ptr','cand','labels')]
    w=np.diff(p)
    cold=cold_rows(c,p,15)
    use=np.repeat(w>2,w)
    old=np.load(SELECTED/'recheck/scores.npy')
    prior=np.load(root/'start.npy')
    control=metrics(p,y,old)
    assert abs(control[:,0].mean()-.8060483933812218)<1.e-10
    results=[]
    for i in range(1,8):
        if not (root/f'dev{i}.npy').exists():break
        v=np.load(root/f'dev{i}.npy')
        for s in [.1,.25,.4]:
            z=old.copy()
            z[use]+=np.float32(s)*(v-prior)
            m=metrics(p,y,z)
            d=m[:,0]-control[:,0]
            r=dict(epoch=i,weight=s,auc=m[:,0].mean(),**change(ctx[:,1],d),gains=(m-control).mean(0).tolist(),
                   cold=d[cold&(w>2)].mean(),long=d[w>40].mean(),late=d[ctx[:,2]%86400>=17*3600].mean())
            print(i,s,*(round(r[k],7) for k in ['auc','delta','cold','long','late']),flush=True)
            results.append(r)
    (root/'ensemble.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':run(sys.argv[1])
