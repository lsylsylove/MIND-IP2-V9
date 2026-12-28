"""Check for duplicate evidence by reducing the earlier return corrections during fusion."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.transfer_v13 import H,prepare,metrics,change,V9
R=V9.parent

def components(day):
    if day==14:
        a=np.load(R/'v7_return_calibration/learned/train_delta.npy')
        n=np.load(R/'v8/temporal12/delta.npy')
        t=np.load(R/'v8/trees12/delta.npy')
        return .25*a,.8/.7*.25*n,.8/.7*.5*t
    a=np.load(R/'v7_return_calibration/calibration_test.npy',mmap_mode='r')[1]
    n,t=np.load(R/'v8/pred_test.npy',mmap_mode='r')
    return .175*a,.2*n,.4*t

def run():
    root=H/'run7941'
    out=[]
    for day in [14,15]:
        p,c,y,ctx,z,cold=prepare(day,root)
        w=np.diff(p)
        use=np.repeat(w>2,w)
        base=metrics(p,y,z)
        a,n,t=components(day)
        rows=[]
        for ep in [3,5]:
            d=np.load(root/f'delta{day}_{ep}.npy')
            for name,offset in [('neural',n),('tree',t),('joint',a+n+t)]:
                for ratio in (.5,1.):
                    v=d-ratio*offset
                    for alpha in (.1,.25,.4):
                        new=z.copy()
                        new[use]+=np.clip(alpha*v,-.65,.65)
                        m=metrics(p,y,new)
                        gain=m[:,0]-base[:,0]
                        r=dict(day=day,epoch=ep,component=name,ratio=ratio,weight=alpha,
                            auc=m[:,0].mean(),**change(ctx[:,1],gain),gains=(m-base).mean(0).tolist(),
                            cold=gain[cold&(w>2)].mean(),long=gain[w>40].mean(),cold_long=gain[cold&(w>40)].mean())
                        rows.append(r)
            print(day,ep,'best so far',max(rows,key=lambda k:k['auc']),flush=True)
        out.append(rows)
    candidates=[]
    for a,b in zip(*out):
        assert all(a[k]==b[k] for k in ('component','epoch','weight','ratio'))
        if min(*a['gains'],*b['gains'],a['cold_long'],a['cold'],b['long'],b['cold'],a['ci95'][0],b['ci95'][0])>0:
            candidates.append([a,b])
    (root/'substitute.json').write_text(json.dumps(dict(results=out,candidates=candidates),indent=2))
    print('Passed',len(candidates),flush=True)
if __name__=='__main__':run()
