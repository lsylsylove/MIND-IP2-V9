"""Check agreement of local derivatives on the long-slate population."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.benchmark_v17 import baseline,V16
from scripts.probe_v17 import weights
from scripts.rank_resize_v19 import V19,inputs

def diagnose():
    result={}
    for day in [14,15]:
        ctx,p,y,w,cold,z,d,update=baseline(day)
        width=np.repeat(w,w)
        a=inputs(day)
        k=width>2
        g=weights(p,y,z)
        wide=(w>40)&(cold if day==14 else True)
        mat=[g*np.repeat(wide,w)/wide.sum()]
        if day==14:
            val=ctx[:,2]%86400>=17*3600
            mask=np.repeat(val,w)
            late=np.load(V16/'late.npy')+update[mask]
            grad=np.zeros_like(g)
            grad[mask]=weights(np.r_[0,w[val].cumsum()],y[mask],late)
            mat.append(grad*np.repeat(wide,w)/(wide&val).sum())
        m=np.stack(mat,1)[k].astype('f')
        sd=np.maximum(a[::79].astype('f').std(0),.001)
        v=np.zeros((len(mat),32),'d')
        for i in range(0,len(a),250000):
            sl=slice(i,i+250000)
            v+=m[sl].T@np.clip(a[sl].astype('f')/sd,-5,5)
        result[str(day)]=dict(sd=sd.tolist(),v=v.tolist())
        print(day,np.round(v,5),flush=True)
    (V19/'directions.json').write_text(json.dumps(result,indent=2))
    r=np.array(result['14']['v']+result['15']['v'])
    x=np.where((r>0).all(0)|(r<0).all(0),np.abs(r).min(0),0.)
    print([(int(k),r[:,k].round(5).tolist()) for k in np.argsort(-x) if x[k]>0])
if __name__=='__main__':diagnose()
