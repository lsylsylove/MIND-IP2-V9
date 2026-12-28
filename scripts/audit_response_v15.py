"""Decompose article response corrections, checking generalization by list size."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.rank_response_v15 import features,load,V14,V15,metrics,cold_rows,change,digest

def restore():
    checkpoint=torch.load(V15/'rank.pt',map_location='cuda',weights_only=True)
    assert checkpoint['code']==digest(Path('scripts/rank_response_v15.py'))
    nets=[]
    for state in checkpoint['models']:
        m=nn.Sequential(nn.Linear(48,96),nn.SiLU(),nn.Dropout(.2),nn.Linear(96,32),nn.SiLU(),nn.Linear(32,1)).cuda()
        m.load_state_dict(state)
        nets.append(m.eval())
    return checkpoint['scale'],checkpoint['coef'],nets

@torch.inference_mode()
def pieces(x,models):
    scale,coef,nets=models
    out=np.empty((len(x),10),'f')
    def value(a):
        return sum(m(a.flatten(1)).flatten() for m in nets)/(len(nets)*coef[0])
    for i in range(0,len(x),262144):
        sl=slice(i,i+262144)
        a=(torch.tensor(x[sl],device='cuda').float()/scale).clamp(-6,6).reshape(-1,8,6)
        lin=(a*coef[9:].reshape(8,6)/coef[0])[:,:,:4].sum(2)
        full=value(a)
        null=value(torch.zeros_like(a[:1]))
        cond=a.clone()
        cond[:,:,4:]=0
        # Separate conditional terms from global popularity and raw reader-profile effects.
        rest=a-cond
        v=value(rest)
        nov=a.clone()
        nov[:,:,5]=0
        r=[full-null,full-v,value(cond)-null,v-null,full-value(nov),
           lin[:,:2].sum(1),lin[:,2:6].sum(1),lin[:,6],lin[:,7],lin.sum(1)]
        out[sl]=torch.stack(r,1).clamp(-.6,.6).cpu().numpy()
    assert np.isfinite(out).all()
    return out

def data(day):
    split='train' if day==14 else 'test'
    ctx,p,y,c=[load(split,k) for k in ['ctx','ptr','labels','cand']]
    w=np.diff(p)
    sel=(ctx[:,2]//86400==day)&(w>2 if day==14 else w>=2)
    ix=np.repeat(sel,w)
    w,ctx,y,c=w[sel],ctx[sel],y[ix],c[ix]
    p=np.r_[0,w.cumsum()]
    cold=cold_rows(c,p,day)&(w>2)
    base=(np.load(V14.parent/'v13/holdout/base14.npy')+.25*np.load(V14/'net_delta14.npy') if day==14
          else np.load(V14/'candidate_test.npy'))
    return ctx,p,y,c,w,cold,base

def audit(day):
    x=features(day)
    raw=pieces(x,restore())
    ctx,p,y,c,w,cold,base=data(day)
    pred=np.zeros((len(c),10),'f')
    pred[np.repeat(w>2,w)]=raw
    np.save(V15/f'parts_{day}.npy',pred)
    old=np.load(V15/f'delta_{day}.npy',mmap_mode='r')
    np.testing.assert_allclose(pred[:,0],old[:,1],atol=2.e-6)
    np.testing.assert_allclose(pred[:,9],old[:,2],atol=2.e-6)
    ref=metrics(p,y,base)
    res=[]
    for j,name in enumerate(['net','subtract','slope','nuisance','raw','prior','history','repeat','size','linear']):
        for a in [.15,.4]:
            m=metrics(p,y,base+a*pred[:,j])
            d=m[:,0]-ref[:,0]
            r=dict(day=day,name=name,alpha=a,gains=(m-ref).mean(0).tolist())
            for key,group in [('all',w>0),('cold',cold),('wide',w>40),('small',(w>2)&(w<=10)),('medium',(w>10)&(w<=40))]:
                r[key]=change(ctx[group,1],d[group])
            res.append(r)
            print(day,name,a,*(round(1e6*r[k]['delta']) for k in ['all','cold','wide','small','medium']),flush=True)
    (V15/f'audit_{day}.json').write_text(json.dumps(res,indent=2))

if __name__=='__main__':
    for day in (14,15):audit(day)
