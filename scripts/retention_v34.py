"""Fit P(kept on return | clicked or skipped, context excluding the item)."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.interest_v25 import indices,load,digest,query,CUTOFF
from scripts.transition_features import DATA
V34=Path('outputs/rerank/v34')
STORE=DATA.parent/'cache_v34'
SEEDS=(3401,5711,2879)
def cache(key):
    return np.load(DATA/'transitions'/(key+'.npy'),mmap_mode='r')
def features(obs):
    # Withhold the target's presence from both overlap and destination width.
    gap,a,b,kept,shared=obs[:,:5].T
    num=shared-kept
    left=a-1
    right=b-kept
    yes=obs[:,13]
    tot=yes/np.maximum(obs[:,10],1.e-18)
    # Remove the original page width factor from the mass and rescale smoothing.
    scale=(b/np.maximum(right,1))**2
    avail=yes/np.maximum(tot-.25+.25/scale,1.e-7)
    avail=np.clip(avail,0.,1.)
    return np.stack([np.log1p(t) for t in (gap,left,right,num,left-num,right-num,obs[:,9],yes*scale)]+
                    [num/left,num/np.maximum(right,1),avail,np.sqrt(avail),np.sqrt(1.-avail),
                    (num==left),(num==right),(num==0)],1).astype('f')

def labeled(days):
    assert all(9<=d<=12 for d in days)
    ctx,p=load('train','ctx'),load('train','ptr')
    off=cache('offsets')[:len(ctx)+1]
    prev=cache('previous')[:len(ctx)]
    take=np.flatnonzero(np.isin(ctx[:,2]//86400,days)&(np.diff(off)>2)&(ctx[prev,2]//86400==ctx[:,2]//86400))
    assert (prev[take]>=0).all() and (ctx[prev[take],2]<ctx[take,2]).all()
    obs=cache('observations')[indices(off,take)]
    y=load('train','labels')[indices(p,prev[take])]
    return [torch.as_tensor(a,device='cuda') for a in (features(obs),y.astype('int64'),obs[:,3].copy())]

class Retention(nn.Module):
    def __init__(self):
        super().__init__()
        self.m=nn.Sequential(nn.Linear(16,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),
                             nn.Linear(96,64),nn.SiLU(),nn.Linear(64,2))
    def forward(self,x):return self.m(x).float()

def train():
    x,y,k=labeled([9,10,11])
    xv,yv,kv=labeled([12])
    print('Fit and holdout',len(x),len(xv),'clicks',int(y.sum()),int(yv.sum()),flush=True)
    mean,sd=x.mean(0),x.std(0).clamp_min(.005)
    x=((x-mean)/sd).clamp(-6,6)
    xv=((xv-mean)/sd).clamp(-6,6)
    states=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=Retention().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.005,fused=True)
        for ep in range(10):
            losses=[]
            net.train()
            for ix in torch.randperm(len(x),device='cuda').split(16384):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits=net(x[ix]).gather(1,y[ix,None]).flatten()
                loss=F.binary_cross_entropy_with_logits(logits,k[ix])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.detach())
            opt.param_groups[0]['lr']*=.86
            with torch.no_grad():
                net.eval()
                logits=torch.cat([net(a) for a in xv.split(100000)])
                loss=F.binary_cross_entropy_with_logits(logits.gather(1,yv[:,None]).flatten(),kv)
                print(seed,ep+1,torch.stack(losses).mean().item(),loss.item(),flush=True)
        states.append(net.state_dict())
    ck=dict(states=states,mean=mean,sd=sd,code=digest(Path(__file__)),seeds=SEEDS)
    torch.save(ck,V34/'posterior.pt')
    keep=estimator(ck)(xv.cpu().numpy(),standard=True)
    data={}
    for i in range(2):
        mask=yv.cpu().numpy()==i
        data[i]=dict(n=int(mask.sum()),true=float(kv.cpu().numpy()[mask].mean()),
                     predicted=float(keep[mask,i].mean()),counterfactual=float(keep[mask,1-i].mean()))
    print(data,flush=True)
    (V34/'retention.json').write_text(json.dumps(data,indent=2))
def estimator(ck=None):
    if ck is None:ck=torch.load(V34/'posterior.pt',weights_only=True,map_location='cuda')
    assert ck['code']==digest(Path(__file__))
    nets=[]
    for s in ck['states']:
        net=Retention().cuda()
        net.load_state_dict(s)
        nets.append(net.eval())
    @torch.inference_mode()
    def predict(x,standard=False):
        a=torch.as_tensor(x,device='cuda')
        if not standard:a=((a-ck['mean'])/ck['sd']).clamp(-6,6)
        return torch.cat([sum(net(t).sigmoid() for net in nets)/len(nets)
                          for t in a.split(100000)]).cpu().numpy().clip(.00001,.99999)
    return predict
if __name__=='__main__':train()
