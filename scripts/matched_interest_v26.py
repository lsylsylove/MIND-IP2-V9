"""Train history-matched residuals with two heads for broad and recently labeled choices."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.functional import softplus
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.train_interest_v25 import inputs,offset,query,tensor,load,Sample,digest,fit
from scripts.refit_v26 import V26
from scripts.interest_v25 import V25

class Interest(nn.Module):
    def __init__(self):
        super().__init__()
        def head(n):
            return nn.Sequential(nn.Linear(n,96),nn.SiLU(),nn.Dropout(.25),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
        self.globe=head(48)
        self.local=head(96)
    def forward(self,x):
        a=x.unflatten(-1,(8,12))
        broad,recent=a.split(6,dim=-1)
        b=broad.flatten(-2)
        d=recent.flatten(-2)
        return self.globe(b).squeeze(-1).float(),(self.local(torch.cat((b,d),-1)).squeeze(-1).float()*(d.sum(-1)>0))

def fit_model():
    split,rows,w,pos=query(13)
    sampler=Sample(np.r_[0,w.cumsum()],load(split,'labels')[pos])
    x=tensor(inputs(13))
    z=tensor(offset(pos)+np.load(V26/'refresh.npy'))
    scale=x[::47].float().std(0).clamp_min(.01)
    def val(ix):return (x[ix].float()/scale).clamp(0,7)
    torch.manual_seed(2609)
    sample=sampler(8)
    f=torch.cat([z[sample][...,None],val(sample)],2)
    c=fit((f[:,:1]-f[:,1:]).reshape(-1,97))
    print('Temperature',c[0].item(),'norm',c[1:].norm().item(),flush=True)
    del f
    states=[]
    for seed in (2609,6173,9547):
        torch.manual_seed(seed)
        net=Interest().cuda()
        optim=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.03,fused=True)
        for e in range(6):
            ix=sampler(16)
            losses=[]
            for group in torch.randperm(len(ix),device='cuda').split(4096):
                a=ix[group]
                optim.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    b,d=net(val(a))
                adj=z[a]*c[0]+b+d
                loss=softplus(adj[:,1:]-adj[:,:1]).mean()+.012*(b.square()+d.square()).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                optim.step()
                losses.append(loss.detach())
            optim.param_groups[0]['lr']*=.85
            print(seed,e,torch.stack(losses).mean().item(),flush=True)
        states.append(net.eval().state_dict())
    torch.save(dict(states=states,c=c,scale=scale,code=digest(Path(__file__)),refresh=digest(V26/'refresh.npy')),V26/'model.pt')

@torch.inference_mode()
def predict(day):
    ck=torch.load(V26/'model.pt',map_location='cuda',weights_only=True)
    assert ck['code']==digest(Path(__file__))
    nets=[]
    for state in ck['states']:
        net=Interest().cuda()
        net.load_state_dict(state)
        nets.append(net.eval())
    x=inputs(day)
    c=ck['c']
    out=np.empty((len(x),5),'f')
    for start in range(0,len(x),200000):
        sl=slice(start,start+200000)
        a=(tensor(x[sl]).float()/ck['scale']).clamp(0,7)
        centered=torch.stack([torch.stack(net(a)) for net in nets]).mean(0)
        b,d=centered
        b=b-sum(net.globe(a[:1,:48]*0).flatten() for net in nets)/len(nets)
        ctrl=a.clone()
        ctrl[:,:36]=0
        prior=torch.stack([torch.stack(net(ctrl)) for net in nets]).mean(0)
        out[sl]=(torch.stack([b+d,b,d,centered.sum(0)-prior.sum(0),a@c[1:]],1)/c[0]).clamp(-.65,.65).cpu().numpy()
    assert np.isfinite(out).all()
    return out
if __name__=='__main__':
    fit_model()
    for d in [14,15]:
        np.save(V26/f'pred_{d}.npy',predict(d))
        print('Saved',d,flush=True)
