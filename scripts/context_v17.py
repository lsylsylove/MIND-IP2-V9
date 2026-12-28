"""Follow up on consistent AUC gradients. Selection remains exploratory."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.benchmark_v17 import V17,load,check
COLUMNS={'audience':[22,23],'exposure':[15],'omission':[10,11],'visibility':[7,15]}

def columns(split,ix):
    out=np.empty((len(ix),7),'f')
    k=0
    for key,cols in COLUMNS.items():
        src=load(split,key)
        for i in range(0,len(ix),500000):
            sl=slice(i,i+500000)
            out[sl,k:k+len(cols)]=src[ix[sl,None],cols]
        k+=len(cols)
    assert np.isfinite(out).all()
    return out

def statistics():
    w=np.diff(load('train','ptr'))
    rows=np.flatnonzero((load('train','ctx')[:,2]//86400==12)&(w>2))
    p=load('train','ptr')
    rng=np.random.default_rng(1712)
    r=rows[rng.choice(len(rows),min(25000,len(rows)),replace=False)]
    r.sort()
    ix=np.repeat(p[r]-np.r_[0,w[r].cumsum()[:-1]],w[r])+np.arange(w[r].sum())
    a=columns('train',ix)
    stats=dict(mean=a.mean(0,dtype='d').tolist(),sd=a.std(0,dtype='d').tolist())
    (V17/'scale.json').write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)

def parts(a,w):
    s=json.loads((V17/'scale.json').read_text())
    x=np.clip((a-np.array(s['mean'],'f'))/np.array(s['sd'],'f'),-4,4)
    width=np.repeat(w,w)
    wide=width>40
    late=-(x[:,2]+x[:,3])*.5
    group=np.where(wide,-x[:,0],x[:,1])
    alt=np.where(wide,-x[:,2],-.5*(x[:,5]+x[:,6]))
    mixed=(late+group+alt)/3
    out=np.stack([late,group,alt,mixed],1)
    out[width<=2]=0
    return out

def build(split,ix,w,cold):
    a=columns(split,ix)
    raw=parts(a,w)
    np.save(V17/f'context_{split}.npy',raw)
    return [raw[:,j]*alpha for j in range(4) for alpha in (.05,.12,.25)]
if __name__=='__main__':
    statistics()
    check(build,'context')
