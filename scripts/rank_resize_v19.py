"""Fit retention asymmetry innovations on day 12, with article-level controls."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.resize_v19 import V19,CACHE,ROOT,load,digest
from scripts.select_response_v15 import V15
from scripts.rank_pairs_v16 import Sample,V16
from scripts.benchmark_v17 import check
from scripts.controlled_response_v15 import tensor,network
SEEDS=(1913,5127)

def inputs(day):
    path=CACHE/f'response_{day}.npy'
    info=json.loads(path.with_suffix('.json').read_text())
    assert info['sha256']==digest(path) and info['cpp']==digest(Path('src/resize_v19.cpp'))
    x=np.load(path,mmap_mode='r')
    assert x.shape[1]==32
    return x

def train():
    torch.manual_seed(1913)
    ctx,p,y=[load('train',k) for k in ['ctx','ptr','labels']]
    w=np.diff(p)
    sel=(ctx[:,2]//86400==12)&(w>2)
    ix=np.flatnonzero(np.repeat(sel,w))
    sample=Sample(np.r_[0,w[sel].cumsum()],y[ix])
    x=tensor(inputs(12))
    z=tensor(np.load(ROOT/'early.npy',mmap_mode='r')[ix])
    assert len(x)==len(z) and x.isfinite().all()
    print('Training',sel.sum(),len(ix),flush=True)
    # Existing feedback, temporal context, and response curves are nuisance effects.
    raw=np.empty((len(z),128),'f2')
    for path,sl in [(ROOT.parent/'v8/features/evidence_train.npy',slice(0,32)),
                    (ROOT.parent/'v8/features/calibrated_train.npy',slice(32,48))]:
        raw[:,sl]=np.load(path,mmap_mode='r')[ix]
    raw[:,48:96]=np.load(V15/'response_12.npy',mmap_mode='r')
    raw[:,96:]=np.load(V16/'response_12.npy',mmap_mode='r')
    ctrl=tensor(raw)
    del raw
    scale=lambda f:f[::43].float().square().mean(0).sqrt().clamp_min(.002)
    sc,sx=scale(ctrl),scale(x)
    def values(t,idx,s):return (t[idx].float()/s).clamp(-6,6)
    # Pairwise Newton step with jointly estimated temperature, control and innovation terms.
    ids=sample(8)
    t=torch.cat([z[ids][...,None],values(ctrl,ids,sc),values(x,ids,sx)],2)
    m=(t[:,:1]-t[:,1:]).reshape(-1,161)
    del t,ids
    reg=torch.full((161,),.018,device='cuda')
    reg[:129]=.005
    reg[0]=0.
    coef=torch.zeros_like(reg)
    coef[0]=1.
    for _ in range(7):
        prob=torch.sigmoid(-(m@coef))
        grad=reg*coef-(m.T@prob)/len(prob)
        h=torch.diag(reg)+m.T@(m*(prob*(1-prob))[:,None])/len(prob)
        coef-=torch.linalg.solve(h,grad)
    assert torch.isfinite(coef).all() and coef[0]>0
    print('Temperature',coef[0].item(),'norms',coef[129:].reshape(4,8).norm(dim=1).tolist(),flush=True)
    # Additional fit for longer lists, using the same initial prior and controls.
    long_coef=coef.clone()
    active=tensor(np.repeat(w[sel]>40,8))
    ml=m[active]
    for _ in range(6):
        prob=torch.sigmoid(-(ml@long_coef))
        grad=reg*long_coef-(ml.T@prob)/len(prob)
        h=torch.diag(reg)+ml.T@(ml*(prob*(1-prob))[:,None])/len(prob)
        long_coef-=torch.linalg.solve(h,grad)
    assert torch.isfinite(long_coef).all() and long_coef[0]>0
    del ml,m,prob
    torch.cuda.empty_cache()
    states=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=network(32)
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.03,fused=True)
        for ep in range(6):
            ids=sample(16)
            losses=[]
            for row in ids[torch.randperm(len(ids),device='cuda')].split(4096):
                opt.zero_grad(set_to_none=True)
                prior=z[row]*coef[0]+values(ctrl,row,sc)@coef[1:129]
                a=values(x,row,sx)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    d=model(a).squeeze(-1).float()
                pred=prior+d
                loss=nn.functional.softplus(pred[:,1:]-pred[:,:1]).mean()+.006*d.square().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.detach())
            opt.param_groups[0]['lr']*=.87
            print(seed,ep,torch.stack(losses).mean().item(),flush=True)
        states.append(model.eval().state_dict())
    torch.save(dict(scale=sx,coef=coef,long_coef=long_coef,states=states,seeds=SEEDS,source=digest(Path(__file__))),V19/'resize.pt')
    print('Peak GPU memory GiB',torch.cuda.max_memory_allocated()/2**30,flush=True)

@torch.inference_mode()
def predict(day):
    ck=torch.load(V19/'resize.pt',map_location='cuda',weights_only=True)
    assert ck['source']==digest(Path(__file__))
    sx,coef=ck['scale'],ck['coef']
    nets=[]
    for state in ck['states']:
        m=network(32)
        m.load_state_dict(state)
        nets.append(m.eval())
    def value(a):
        return sum(net(a).flatten() for net in nets)/len(nets)
    x=inputs(day)
    out=np.zeros((len(x),8),'f')
    wc=ck['long_coef']
    for start in range(0,len(x),250000):
        sl=slice(start,start+250000)
        a=(tensor(x[sl]).float()/sx).clamp(-6,6)
        b=a.clone().reshape(-1,4,8)
        b[:,:,:5]=0
        d=value(a)
        pred=torch.stack([a@coef[129:],(a-b.reshape(-1,32))@coef[129:],d-value(torch.zeros_like(a[:1])),d-value(b.flatten(1))],1)
        wide=torch.stack([a@wc[129:],(a-b.reshape(-1,32))@wc[129:]],1)
        # Remove directional effects while preserving the symmetric retention signal.
        f=tensor(x[sl]).float().reshape(-1,4,8)
        f[:,:,:2]=f[:,:,:2].mean(2,keepdim=True)
        f[:,:,4:7]=0
        same=(f.flatten(1)/sx).clamp(-6,6)
        asym=torch.stack([(a-same)@coef[129:],d-value(same)],1)
        out[sl]=torch.cat([pred/coef[0],wide/wc[0],asym/coef[0]],1).clamp(-.5,.5).cpu().numpy()
    assert np.isfinite(out).all()
    return out


def candidates(raw,w):
    wide=np.repeat(w>40,w)
    for k in range(8):
        d=raw[:,k]
        if k in (4,5):d=np.where(wide,d,raw[:,k-4])
        for alpha in (.2,.5):
            yield alpha*d

def build(split,ix,w,cold):
    day=14 if split=='train' else 15
    raw=np.zeros((len(ix),8),'f')
    raw[np.repeat(w>2,w)]=predict(day)
    np.save(V19/f'pred_{day}.npy',raw)
    return list(candidates(raw,w))

if __name__=='__main__':
    if '--evaluate' not in sys.argv:train()
    results=check(build,'resize_v19')
    (V19/'grid.json').write_text(json.dumps(results,indent=2))
