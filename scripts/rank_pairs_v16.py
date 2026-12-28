"""Fit pair-conditioned innovations on day 12, with article-level controls."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.paired_response_v16 import V16,ROOT,load,digest
from scripts.select_response_v15 import data,measure,unrefreshed,combine,V15
from scripts.support_response_v15 import shrink,support
from scripts.replay_response_v15 import correction
from scripts.controlled_response_v15 import tensor,network
SEEDS=(1671,6519)

def inputs(day):
    path=V16/f'response_{day}.npy'
    info=json.loads(path.with_suffix('.json').read_text())
    assert info['sha256']==digest(path) and info['cpp']==digest(Path('src/paired_response_v16.cpp'))
    x=np.load(path,mmap_mode='r')
    assert x.shape[1]==32
    return x

class Sample:
    def __init__(self,p,y):
        self.parts=[]
        for target in [1,0]:
            ix=np.flatnonzero(y==target)
            start=np.searchsorted(ix,p)
            w=np.diff(start)
            assert w.min()>0
            self.parts.append((tensor(ix),tensor(start[:-1,None]),tensor(w[:,None])))
    def __call__(self,neg):
        def draws(part,k):
            pool,off,w=part
            u=torch.rand((len(w),k),device='cuda',dtype=torch.float64)
            return pool[off+(u*w).long()]
        return torch.cat([draws(self.parts[0],1),draws(self.parts[1],neg)],1)

def train():
    torch.manual_seed(1671)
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
    raw=np.empty((len(z),96),'f2')
    for path,sl in [(ROOT.parent/'v8/features/evidence_train.npy',slice(0,32)),
                    (ROOT.parent/'v8/features/calibrated_train.npy',slice(32,48))]:
        raw[:,sl]=np.load(path,mmap_mode='r')[ix]
    raw[:,48:]=np.load(V15/'response_12.npy',mmap_mode='r')
    ctrl=tensor(raw)
    del raw
    scale=lambda f:f[::43].float().square().mean(0).sqrt().clamp_min(.002)
    sc,sx=scale(ctrl),scale(x)
    def values(t,idx,s):return (t[idx].float()/s).clamp(-6,6)
    # Pairwise Newton step with jointly estimated temperature, control and innovation terms.
    ids=sample(10)
    t=torch.cat([z[ids][...,None],values(ctrl,ids,sc),values(x,ids,sx)],2)
    m=(t[:,:1]-t[:,1:]).reshape(-1,129)
    del t,ids
    reg=torch.full((129,),.018,device='cuda')
    reg[:97]=.005
    reg[0]=0.
    coef=torch.zeros_like(reg)
    coef[0]=1.
    for _ in range(7):
        prob=torch.sigmoid(-(m@coef))
        grad=reg*coef-(m.T@prob)/len(prob)
        h=torch.diag(reg)+m.T@(m*(prob*(1-prob))[:,None])/len(prob)
        coef-=torch.linalg.solve(h,grad)
    assert torch.isfinite(coef).all() and coef[0]>0
    print('Temperature',coef[0].item(),'norms',coef[97:].reshape(4,8).norm(dim=1).tolist(),flush=True)
    del m,prob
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
                prior=z[row]*coef[0]+values(ctrl,row,sc)@coef[1:97]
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
    torch.save(dict(scale=sx,coef=coef,states=states,seeds=SEEDS,source=digest(Path(__file__))),V16/'pairs.pt')
    print('Peak GPU memory GiB',torch.cuda.max_memory_allocated()/2**30,flush=True)

@torch.inference_mode()
def predict(day):
    ck=torch.load(V16/'pairs.pt',map_location='cuda',weights_only=True)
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
    out=np.zeros((len(x),4),'f')
    for start in range(0,len(x),250000):
        sl=slice(start,start+250000)
        a=(tensor(x[sl]).float()/sx).clamp(-6,6)
        b=a.clone().reshape(-1,4,8)
        b[:,:,:5]=0
        d=value(a)
        pred=torch.stack([a@coef[97:],(a-b.reshape(-1,32))@coef[97:],d-value(torch.zeros_like(a[:1])),d-value(b.flatten(1))],1)
        out[sl]=(pred/coef[0]).clamp(-.5,.5).cpu().numpy()
    assert np.isfinite(out).all()
    return out

def reference(day):
    ctx,p,y,c,w,cold,base=data(day)
    choice=json.loads((V15/'choice.json').read_text())
    parts=np.load(V15/f'parts_{day}.npy',mmap_mode='r')
    prior=shrink(combine(parts,w,choice['mode']),w,support(day),choice['shrink'])
    delta=correction(choice,cold,w,np.load(V15/f'controlled_delta_{day}.npy'),prior)
    if day==15:np.testing.assert_array_equal(base+delta,np.load(V15/'candidate_test.npy'))
    return ctx,p,y,w,cold,base+delta,delta

def check():
    results={}
    for day in (14,15):
        ctx,p,y,w,cold,base,d=reference(day)
        raw=np.zeros((len(y),4),'f')
        raw[np.repeat(w>2,w)]=predict(day)
        np.save(V16/f'pred_{day}.npy',raw)
        preds=[raw[:,j]*a for j in range(4) for a in (.15,.4,.8)]
        results[str(day)]=measure(str(day),ctx,p,y,w,cold,base,preds)
        if day==15:
            results['original']=measure('original',ctx,p,y,w,cold,unrefreshed(w,cold)+d,preds)
    (V16/'grid.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    if '--evaluate' not in sys.argv:train()
    check()
