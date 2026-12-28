"""Calibrate conditional response after accounting for existing feedback models."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.rank_response_v15 import V15,V14,ROOT,digest,load,features,sample
from scripts.build_v10 import CACHE
from scripts.select_response_v15 import data,measure,unrefreshed,combine
from scripts.support_response_v15 import support,shrink
SEEDS=[1537,2015,9371]

def network(dim):
    return nn.Sequential(nn.Linear(dim,128),nn.SiLU(),nn.Dropout(.25),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1)).cuda()

def tensor(x):
    return torch.tensor(x,device='cuda')

def train():
    ctx,p,y=[load('train',k) for k in ('ctx','ptr','labels')]
    w=np.diff(p)
    sel=(ctx[:,2]//86400==12)&(w>2)
    q=np.r_[0,w[sel].cumsum()]
    ix=np.flatnonzero(np.repeat(sel,w))
    labels=y[ix]
    root=V14.parent
    prior=tensor(np.load(ROOT/'early.npy',mmap_mode='r')[ix])
    x=tensor(features(12)).reshape(-1,8,6)[:,:,:4].reshape(-1,32).contiguous()
    ctrl=torch.empty((len(ix),96),dtype=torch.float16,device='cuda')
    col=0
    for path,compact in [(root/'v8/features/calibrated_train.npy',False),(root/'v8/features/evidence_train.npy',False),
                         (root/'v9/response_train.npy',False),(CACHE/'slate_12.npy',True),(root/'v13/holdout/known_12.npy',True)]:
        a=np.load(path,mmap_mode='r')
        print('Control',path,a.shape,flush=True)
        assert len(a)==(len(ix) if compact else len(y))
        for i in range(0,len(ix),500000):
            sl=slice(i,i+500000)
            ctrl[sl,col:col+a.shape[1]]=tensor(a[sl] if compact else a[ix[sl]])
        col+=a.shape[1]
    assert col==95
    ctrl[:,95]=tensor(np.repeat(np.log(w[sel]),w[sel]))
    assert x.isfinite().all() and ctrl.isfinite().all()
    def scale(a):return a[::31].float().square().mean(0).sqrt().clamp_min(.005)
    sx,sc=scale(x),scale(ctrl)
    ids=np.arange(len(q)-1)
    for seed in SEEDS:
        torch.manual_seed(seed)
        control,conditional=network(96),network(32)
        temp=nn.Parameter(torch.tensor(.87,device='cuda'))
        params=list(control.parameters())+list(conditional.parameters())+[temp]
        opt=torch.optim.AdamW(params,lr=.002,weight_decay=.03,fused=True)
        for ep in range(7):
            idx=tensor(sample(q,labels,ids,16,seed+ep).reshape(-1,17))
            losses=[]
            for row in idx[torch.randperm(len(ids),device='cuda')].split(4096):
                opt.zero_grad(set_to_none=True)
                a=(ctrl[row].float()/sc).clamp(-6,6)
                b=(x[row].float()/sx).clamp(-6,6)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    c=control(a).squeeze(-1).float()
                    d=conditional(b).squeeze(-1).float()
                z=prior[row]*temp+c
                loss=nn.functional.softplus(z[:,1:]-z[:,:1]).mean()
                if ep>=2:
                    delta=z.detach()+d
                    loss=loss+nn.functional.softplus(delta[:,1:]-delta[:,:1]).mean()+.006*d.square().mean()
                loss=loss+.001*c.square().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.detach())
            opt.param_groups[0]['lr']*=.91
            print(seed,ep,torch.stack(losses).mean().item(),temp.item(),flush=True)
        torch.save(dict(state=conditional.state_dict(),scale=sx,temp=temp.item(),seed=seed,
                        source=digest(Path(__file__))),V15/f'controlled_{seed}.pt')

@torch.inference_mode()
def predict(day):
    x=features(day)
    models=[]
    for seed in SEEDS:
        info=torch.load(V15/f'controlled_{seed}.pt',map_location='cuda',weights_only=True)
        assert info['source']==digest(Path(__file__)) and info['seed']==seed and info['temp']>0
        m=network(32)
        m.load_state_dict(info['state'])
        models.append((m.eval(),info['scale'],info['temp']))
    out=np.zeros(len(x),'f')
    for start in range(0,len(x),250000):
        sl=slice(start,start+250000)
        a=tensor(x[sl]).float().reshape(-1,8,6)[:,:,:4].reshape(-1,32)
        z=sum((m((a/s).clamp(-6,6))-m(torch.zeros_like(a[:1])))/t for m,s,t in models)/len(models)
        out[sl]=z.flatten().clamp(-.6,.6).cpu().numpy()
    assert np.isfinite(out).all()
    return out

def check():
    res={}
    for day in (15,14):
        ctx,p,y,c,w,cold,base=data(day)
        d=np.zeros_like(base)
        d[np.repeat(w>2,w)]=predict(day)
        np.save(V15/f'controlled_delta_{day}.npy',d)
        raw=combine(np.load(V15/f'parts_{day}.npy',mmap_mode='r'),w,3)
        prior=shrink(raw,w,support(day),5.)
        preds=[.15*d,.35*d,.6*d,.2*d+.5*prior,.35*d+.5*prior,.2*d+prior]
        res[str(day)]=measure(str(day),ctx,p,y,w,cold,base,preds)
        if day==15:
            res['original']=measure('original',ctx,p,y,w,cold,unrefreshed(w,cold),preds)
        else:
            from scripts.bench_v13 import reference
            b=reference(14)
            z=b.base+.25*np.load(V14/'net_delta14.npy')[b.mask]
            np.testing.assert_array_equal(ctx,b.ctx)
            res['late']=measure('late',ctx[b.val],b.ptr,b.labels,w[b.val],cold[b.val],z,[a[b.mask] for a in preds])
    (V15/'controlled.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':
    if '--evaluate' not in sys.argv:train()
    check()
