"""Fit the fresh-audience residual, compare both before and after history refresh."""
import sys,json
from pathlib import Path
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.history_v12 import baseline,V12,V9,digest,metrics
from scripts.train_v10 import sample
from scripts.fit_v9 import feedback
from scripts.select_v11 import V11,SELECTED,adjustment,SEEDS
from scripts.train_v11 import restore,infer,both

def train(b):
    np.random.seed(193)
    cfg=json.loads((SELECTED/'selection.json').read_text())
    raw=both(b)
    pred=sum(infer(restore(s),raw) for s in SEEDS)/len(SEEDS)
    del raw
    z=b.z+adjustment(pred,np.repeat(b.cold,b.w),cfg['normal'],cfg['novel'])
    np.testing.assert_array_equal(z[b.mask],b.base)
    rows=np.flatnonzero(~b.val)
    ix=sample(b.p,b.y,rows,12,193).reshape(-1,13)
    x=np.load(V12/'personal_14.npy',mmap_mode='r')
    assert len(x)==len(z)
    a=torch.as_tensor(x[ix],device='cuda').float()
    sd=a.square().mean((0,1)).sqrt().clamp_min(.0001)
    a=(a/sd).clamp(-6,6)
    logits=torch.as_tensor(z[ix],device='cuda').float()
    data=torch.cat([logits[...,None],a],dim=-1)
    m=(data[:,:1]-data[:,1:]).reshape(-1,19)
    w=torch.zeros(19,device='cuda')
    w[0]=1.
    # Fit the baseline temperature jointly so that residual size transfers to the original score scale.
    reg=torch.full((19,),.02,device='cuda')
    reg[0]=0.
    for step in range(9):
        q=torch.sigmoid(-(m@w))
        g=reg*w-(m.T@q)/len(q)
        h=torch.diag(reg)+m.T@(m*(q*(1-q))[:,None])/len(q)
        w-=torch.linalg.solve(h,g)
    if w[0]<=0 or not w.isfinite().all():raise ValueError('Invalid regression')
    params=dict(scale=sd.tolist(),coefs=(w[1:]/w[0]).tolist(),temperature=w[0].item(),rows=len(rows),
        baseline=digest(SELECTED/'selection.json'),code=digest(Path(__file__)),seed=193)
    (V12/'linear.json').write_text(json.dumps(params,indent=2))
    print('Temperature and normalized weights',w.tolist(),flush=True)
    return params

def correction(day,params):
    x=np.load(V12/f'personal_{day}.npy',mmap_mode='r')
    sd=np.array(params['scale'],dtype='f')
    coef=np.array(params['coefs'],dtype='f')
    pred=np.zeros(len(x),np.float32)
    for start in range(0,len(x),250000):
        sl=slice(start,start+250000)
        x0=np.clip(x[sl].astype('f')/sd,-6,6)
        pred[sl]=x0@coef
    if not np.isfinite(pred).all():raise ValueError('Nonfinite scores')
    return pred

def evaluate(day):
    b=baseline(day)
    params=train(b) if day==14 else json.loads((V12/'linear.json').read_text())
    x=np.load(V12/f'personal_{day}.npy',mmap_mode='r')
    pred=correction(day,params)[b.sub]
    delta=np.load(V12/('temporal_delta.npy' if day==14 else 'updated_history_delta.npy'))
    known=feedback(np.load(V9/f'known_{b.split}.npy',mmap_mode='r'),json.loads((V9/'feedback.json').read_text())['coefs'])[b.mask]
    known[np.repeat(np.diff(b.ptr)<=2,np.diff(b.ptr))]=0.
    z0=b.base
    out=[]
    for tag,new in [('original',z0),('refreshed',z0+delta),('attenuated',z0+delta-.25*known)]:
        b.base=new
        b.ref=metrics(b.ptr,b.labels,new)
        for name,score in [('network',pred),('text',x[b.sub,2].astype('f')),('topic',x[b.sub,8].astype('f')),('graph',x[b.sub,14].astype('f'))]:
            for weight in ([.25,.5,.75,1.] if name=='network' else [.25,.5]):
                r=b.measure(np.clip(score*weight,-.5,.5))
                out.append(dict(history=tag,name=name,weight=weight,**r))
                print(day,tag,name,weight,*(round(r[k],7) for k in ('auc','delta','cold','wide','late')),flush=True)
    (V12/f'grid_{day}.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':
    for d in (14,15):evaluate(d)
