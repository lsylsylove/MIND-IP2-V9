"""Diagnostic only. Screen for residual ranking bias shared by two labeled periods."""
import json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.rank_pairs_v16 import reference,V16,V15,load,tensor
from scripts.metrics_v10 import metrics
from scripts.residual_tree import FEATURES
V17=V16.parent/'v17'

def weights(p,y,z,width=.2):
    # Differentiate a smooth approximation to each impression's AUC. Every click/non-click pair has equal weight within that impression.
    pos=np.flatnonzero(y)
    neg=np.flatnonzero(y==0)
    pp=np.searchsorted(pos,p)
    pn=p-pp
    m=np.diff(pp)*np.diff(pn)
    if m.min()<=0:raise ValueError('Single-class impression')
    grad=np.zeros(len(z),'f')
    for start in range(0,len(m),50000):
        end=min(start+50000,len(m))
        local=m[start:end]
        ix=np.repeat(np.arange(start,end),local)
        off=np.arange(local.sum())-np.repeat(np.r_[0,local.cumsum()[:-1]],local)
        cols=np.diff(pn)[ix]
        a=pos[pp[ix]+off//cols]
        b=neg[pn[ix]+off%cols]
        kernel=np.exp(-.5*((z[a]-z[b])/width)**2)/(np.sqrt(2*np.pi)*width*m[ix])
        left,right=p[start],p[end]
        grad[left:right]=np.bincount(a-left,kernel,minlength=right-left)-np.bincount(b-left,kernel,minlength=right-left)
    assert np.max(abs(np.add.reduceat(grad,p[:-1])))<1.e-5
    return grad

def study(day):
    ctx,p,y,w,cold,z,_=reference(day)
    pred=np.load(V16/f'pred_{day}.npy',mmap_mode='r')
    z+=np.where(np.repeat((w<=40)|cold,w),.4*pred[:,1],0.)
    split='train' if day==14 else 'test'
    if day==15:np.testing.assert_array_equal(z,np.load(V16/'candidate_test.npy'))
    print(day,'base',metrics(p,y,z).mean(0),flush=True)
    g=weights(p,y,z)
    groups=[(w>2)&cold if day==14 else w>2,(w>40)&cold if day==14 else w>40,(w>2)&(w<=40)]
    mat=tensor(np.stack([g*np.repeat(k,w)/float(k.sum()) for k in groups]).astype('f'))
    out={}
    widths=np.diff(load(split,'ptr'))
    rows=(load(split,'ctx')[:,2]//86400==day)&(widths>2 if day==14 else widths>=2)
    ix=np.flatnonzero(np.repeat(rows,widths))
    for key in [*FEATURES,'depth','readership','revisit','omission','overlap']:
        a=load(split,key)
        if len(a)!=widths.sum() or a.ndim!=2:continue
        sd=tensor(a[ix[::37]]).float().std(0).clamp_min(.01)
        mu=tensor(a[ix[::37]]).float().mean(0)
        gain=torch.zeros((len(groups),a.shape[1]),device='cuda')
        for start in range(0,len(ix),500000):
            sl=slice(start,start+500000)
            x=((tensor(a[ix[sl]]).float()-mu)/sd).clamp(-5,5)
            gain+=mat[:,sl]@x
        for j,v in enumerate(gain.T.tolist()):out[f'{key}.{j}']=v
        print(day,key,round(gain[0].abs().max().item(),6),flush=True)
    (V17/f'probe_{day}.json').write_text(json.dumps(out,indent=2))
    return out

if __name__=='__main__':
    a,b=study(14),study(15)
    for i in [0,1,2]:
        joint={k:min(abs(a[k][i]),abs(b[k][i])) for k in a if a[k][i]*b[k][i]>0}
        print(i,[(k,round(a[k][i],5),round(b[k][i],5)) for k in sorted(joint,key=joint.get,reverse=True)[:8]])
