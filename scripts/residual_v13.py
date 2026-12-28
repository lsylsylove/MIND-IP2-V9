"""Learn to use differences between matched returns and V8 on the earlier part of day 14."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.bench_v13 import updates,metrics,V13,V12S,load,sample,digest
from scripts.compare_transfer import change
from scripts.train_v10 import infer
from scripts.select_v10 import cold_rows

SEEDS=(3169,8247)

class Innovation(nn.Module):
    def __init__(self,scale):
        super().__init__()
        self.register_buffer('scale',scale)
        self.body=nn.Sequential(nn.Linear(40,96),nn.SiLU(),nn.Dropout(.18),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
        self.body[-1].weight.data.mul_(.1)
    def forward(self,x):
        a=(x.float()*self.scale).clamp(-5,5)
        return self.body(a).squeeze(-1).float()

def features(day,w,h):
    a=updates(day)
    if w.sum()!=len(a) or w.min()<3:raise ValueError('Mismatched rows')
    x=np.empty((len(a),40),dtype='f2')
    x[:,:32]=a
    x[:,32:]=np.repeat(np.stack([np.log(w),np.log1p(h),w<=10,w>40,h==0,h>40,w>80,h<5],1),w,axis=0)
    return x

def report(z,old,p,y,ctx,cold):
    actual=metrics(p,y,z)
    diff=actual[:,0]-old[:,0]
    w=np.diff(p)
    large=cold&(w>40)
    return dict(auc=actual[:,0].mean(),**change(ctx[:,1],diff),long=diff[w>40].mean(),
                cold=diff[cold&(w>2)].mean(),cold_long=diff[large].mean(),gains=(actual-old).mean(0).tolist())

def fit(seed,d,x):
    dest=V13/f'net{seed}'
    dest.mkdir(exist_ok=False)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    y,ctx,p,late,cold=[d[k] for k in ('y','ctx','p','val','cold')]
    w=np.diff(p)
    mask=np.repeat(late,w)
    scores=torch.tensor(d['early'],device='cuda')
    rows=np.flatnonzero(~late)
    y0=y[mask]
    p0=np.r_[0,np.cumsum(w[late])]
    z0=d['late']
    m=metrics(p0,y0,z0)
    assert abs(m[:,0].mean()-.771435821360441)<1.e-10
    held=x[torch.tensor(np.flatnonzero(mask),device='cuda')]
    sd=x[torch.as_tensor(np.flatnonzero(~mask)[::43],device='cuda')].float().square().mean(0).sqrt().clamp_min(.002)
    net=Innovation(sd.reciprocal()).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.02,fused=True)
    info=dict(seed=seed,train=len(rows),val=int(late.sum()),code=digest(Path(__file__)),base=digest(V12S/'selection.json'))
    (dest/'config.json').write_text(json.dumps(info,indent=2))
    best=-np.inf
    for epoch in range(8):
        net.train()
        ix=sample(p,y,rng.permutation(rows),20,seed+epoch).reshape(-1,21)
        for q in torch.as_tensor(ix,device='cuda').split(4096):
            opt.zero_grad(set_to_none=True)
            pred=net(x[q])
            z=scores[q]+pred
            loss=F.softplus(z[:,1:]-z[:,:1]).mean()+.01*pred.square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
            opt.step()
        opt.param_groups[0]['lr']*=.83
        delta=infer(net,held)
        r=report(z0+np.clip(delta,-.6,.6),m,p0,y0,ctx[late],cold[late])
        value=.65*r['delta']+.35*r['cold_long']
        print('Held',seed,epoch+1,*(round(r[k],7) for k in ('delta','cold','long','cold_long')),flush=True)
        with (dest/'metrics.jsonl').open('a') as f:f.write(json.dumps(dict(epoch=epoch+1,**r))+'\n')
        if value>best:
            best=value
            (dest/'best.json').write_text(json.dumps(dict(epoch=epoch+1,**r),indent=2))
            torch.save(net.state_dict(),dest/'best.pth')
            np.save(dest/'late.npy',delta)

def restore(seed):
    dest=V13/f'net{seed}'
    cfg=json.loads((dest/'config.json').read_text())
    assert cfg['code']==digest(Path(__file__)) and cfg['base']==digest(V12S/'selection.json')
    state=torch.load(dest/'best.pth',map_location='cuda',weights_only=True)
    net=Innovation(state['scale']).cuda()
    net.load_state_dict(state)
    return net.eval()

def train():
    torch.set_float32_matmul_precision('highest')
    with np.load(V13/'temporal.npz') as d:
        x=torch.tensor(features(14,np.diff(d['p']),d['ctx'][:,3]),device='cuda')
        for seed in SEEDS:fit(seed,d,x)
    del x
    p,c,y,ctx=[load('test',k) for k in ('ptr','cand','labels','ctx')]
    cold=cold_rows(c,p,15)
    z=np.load(V12S/'recheck/scores.npy')
    m=metrics(p,y,z)
    w=np.diff(p)
    mask=np.repeat(w>2,w)
    x=features(15,w[w>2],ctx[w>2,3])
    for seed in SEEDS:
        net=restore(seed)
        pred=infer(net,x)
        np.save(V13/f'net{seed}/dev.npy',pred)
        for a in [.25,.5,1.]:
            cand=z.copy()
            cand[mask]+=np.clip(a*pred,-.6,.6)
            r=report(cand,m,p,y,ctx,cold)
            print('Dev',seed,a,*(round(r[k],7) for k in ('delta','cold','long','cold_long')),flush=True)
if __name__=='__main__':train()
