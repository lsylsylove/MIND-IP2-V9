"""Estimate a correction for plausible alternatives a reader passed over."""
import sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.offers_v28 import V28,inputs,query,tensor,load,digest,CPP
from scripts.train_interest_v25 import Sample,fit,offset
from scripts.refit_v26 import V26
from scripts.fit_style_v27 import predict as style_score
from scripts.matched_interest_v26 import predict as click_score

SEEDS=(2811,6043,8707)
def model():
    return nn.Sequential(nn.Linear(96,96),nn.SiLU(),nn.Dropout(.28),
                         nn.Linear(96,32),nn.SiLU(),nn.Linear(32,1)).cuda()

def fit_model():
    split,rows,w,pos=query(13)
    sampler=Sample(np.r_[0,w.cumsum()],load(split,'labels')[pos])
    # Earlier heads only see training labels, not validation or hidden labels.
    adjust=.75*click_score(13)[:,2]+.85*style_score(13)[:,1]
    z=tensor(offset(pos)+np.load(V26/'refresh.npy')+adjust)
    x=tensor(inputs(13))
    sd=x[::43].float().square().mean(0).sqrt().clamp_min(.01)
    def val(ix):return (x[ix].float()/sd).clamp(-6,6)
    torch.manual_seed(SEEDS[0])
    sample=sampler(8)
    f=torch.cat([z[sample][...,None],val(sample)],2)
    c=fit((f[:,:1]-f[:,1:]).reshape(-1,97))
    print('Temperature',c[0].item(),'norm',c[1:].view(8,12).norm(dim=0).tolist(),flush=True)
    del f
    states=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=model()
        optim=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.035,fused=True)
        for epoch in range(6):
            ix=sampler(16)
            losses=[]
            for g in torch.randperm(len(ix),device='cuda').split(4096):
                a=ix[g]
                optim.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    adj=net(val(a)).squeeze(-1).float()
                v=z[a]*c[0]+adj
                loss=F.softplus(v[:,1:]-v[:,:1]).mean()+.012*adj.square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                optim.step()
                losses.append(loss.detach())
            optim.param_groups[0]['lr']*=.83
            print(seed,epoch+1,torch.stack(losses).mean().item(),flush=True)
        states.append(net.eval().state_dict())
    torch.save(dict(states=states,c=c,sd=sd,seeds=SEEDS,code=digest(Path(__file__)),
                    source=digest(Path('scripts/offers_v28.py')),cpp=digest(CPP)),V28/'model.pt')
    print('GPU GB',torch.cuda.max_memory_allocated()/1.e9,flush=True)

@torch.inference_mode()
def predict(day):
    ck=torch.load(V28/'model.pt',map_location='cuda',weights_only=True)
    assert ck['code']==digest(Path(__file__)) and ck['source']==digest(Path('scripts/offers_v28.py')) and ck['cpp']==digest(CPP)
    nets=[]
    for state in ck['states']:
        net=model()
        net.load_state_dict(state)
        nets.append(net.eval())
    def est(x):
        return sum(net(x).flatten() for net in nets)/len(nets)
    c=ck['c']
    x=inputs(day)
    out=np.empty((len(x),6),'f')
    for i in range(0,len(x),160000):
        sl=slice(i,i+160000)
        a=(tensor(x[sl]).float()/ck['sd']).clamp(-6,6)
        known=a.clone()
        known.unflatten(-1,(8,12))[:,:,4:]=0.
        z=est(a)
        joint=z-est(a*0)
        extra=z-est(known)
        linear=a@c[1:]
        skip=(a-known)@c[1:]
        pred=torch.stack([joint,extra,linear,skip,.5*(extra+skip),.5*(joint+linear)],1)
        mask=a.abs().sum(1)>0
        out[sl]=((pred/c[0]).clamp(-.55,.55)*mask[:,None]).cpu().numpy()
    assert np.isfinite(out).all()
    return out

if __name__=='__main__':
    fit_model()
    for d in [14,15]:
        np.save(V28/f'pred_{d}.npy',predict(d))
        print('Saved',d,flush=True)
