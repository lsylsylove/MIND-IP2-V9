"""Fit a prior-visit residual on day 12, evaluate on days 14 and 15."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.session_v14 import V14,ROOT,load,digest
from scripts.residual_tree import sample
from scripts.metrics_v10 import metrics
from scripts.select_v10 import cold_rows
from scripts.compare_transfer import change

def data(day):
    split='train' if day<=14 else 'test'
    ctx,p,y,c=[load(split,k) for k in ('ctx','ptr','labels','cand')]
    w=np.diff(p)
    sel=(ctx[:,2]//86400==day)&(w>=2)
    ix=np.repeat(sel,w)
    q=np.r_[0,w[sel].cumsum()]
    x=V14/f'session_{day}.npy'
    info=json.loads(x.with_suffix('.json').read_text())
    assert info['sha256']==digest(x) and info['cpp']==digest(Path('src/session_v14.cpp'))
    features=np.load(x,mmap_mode='r')
    assert features.shape==(q[-1],48) and np.isfinite(features).all()
    return ctx[sel],q,y[ix],c[ix],features,ix

def train(seed):
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    ctx,p,y,c,x,ix=data(12)
    z=np.load(ROOT/'early.npy',mmap_mode='r')[ix]
    rows=np.flatnonzero((x[p[:-1],41]>0)&(np.diff(p)>2))
    print('train',len(rows),flush=True)
    scale=torch.tensor(1/np.maximum(.005,x[::101].astype('f').std(0)),device='cuda')
    model=nn.Sequential(nn.Linear(48,128),nn.SiLU(),nn.Dropout(.2),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1)).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.025,fused=True)
    feat=torch.tensor(x,device='cuda')
    prior=torch.tensor(z,device='cuda')
    for ep in range(6):
        ids=torch.tensor(sample(p,y,rows,12,seed+ep).reshape(-1,13),device='cuda')
        losses=[]
        for idx in ids[torch.randperm(len(ids),device='cuda')].split(4096):
            opt.zero_grad(set_to_none=True)
            a=(feat[idx].float()*scale).clamp(-6,6)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                d=model(a).squeeze(-1).float()
            scores=prior[idx]+d
            loss=nn.functional.softplus(scores[:,1:]-scores[:,:1]).mean()+.002*d.square().mean()
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        print(ep,torch.stack(losses).mean().item(),flush=True)
    model.eval()
    torch.save(dict(model=model.state_dict(),scale=scale,seed=seed),V14/f'session_net{seed}.pt')
    return model,scale

@torch.inference_mode()
def predict(models,x):
    parts=[]
    for i in range(0,len(x),262144):
        f=torch.tensor(x[i:i+262144],device='cuda').float()
        d=sum(m((f*s).clamp(-6,6)).flatten() for m,s in models)/len(models)
        parts.append((d*f[:,41]).cpu().numpy())
    return np.concatenate(parts)

def run():
    models=[train(seed) for seed in (1427,9137)]
    results=[]
    for day in [14,15]:
        ctx,p,y,c,x,ix=data(day)
        w=np.diff(p)
        if day==14:
            long=w>2
            mask=np.repeat(long,w)
            z=np.load(V14.parent/'v13/holdout/base14.npy')
            delta=predict(models,x)[mask]
            c,y,ctx,w=c[mask],y[mask],ctx[long],w[long]
            p=np.r_[0,w.cumsum()]
        else:
            assert ix.all()
            z=np.load(V14.parent/'v12_selected/recheck/scores.npy')
            delta=predict(models,x)
            delta[np.repeat(w==2,w)]=0
        np.save(V14/f'net_delta{day}.npy',delta)
        cold=cold_rows(c,p,day)&(w>2)
        ref=metrics(p,y,z)
        print('baseline',day,ref.mean(0),int(cold.sum()),flush=True)
        for weight in [.1,.25,.5,.75,1.]:
            m=metrics(p,y,z+weight*delta)
            diff=m[:,0]-ref[:,0]
            row=dict(day=day,weight=weight,auc=m[:,0].mean(),gains=(m-ref).mean(0).tolist(),
                     all=change(ctx[:,1],diff),cold=change(ctx[cold,1],diff[cold]),wide=diff[w>40].mean())
            results.append(row)
            print(day,weight,row['auc'],row['all']['delta'],row['cold']['delta'],row['wide'],flush=True)
    (V14/'session_grid.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':run()
