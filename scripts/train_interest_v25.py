"""Fit multiple reader-interest kernels against frozen temporal logits."""
from pathlib import Path
import numpy as np
import json,sys
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.interest_v25 import STORE,query,V25,tensor,load,digest,V9
from scripts.unify_v22 import Sample,CUTOFF,SLATE,feedback,src,V21
from scripts.train_offset_v21 import fit,network
SEEDS=(2521,1979)

def inputs(day):
    path=STORE/f'matches_{day}.npy'
    cfg=json.loads(path.with_suffix('.json').read_text())
    assert cfg['code']==digest(Path('scripts/interest_v25.py')) and cfg['sha']==digest(path) and cfg['lexical']==digest(V25/'lexical.json')
    return np.load(path,mmap_mode='r')

def offset(pos):
    ctx,p=load('train','ctx'),load('train','ptr')
    r=(ctx[:,2]//86400==13)&(np.diff(p)>2)
    keep=np.repeat(ctx[r,2]<CUTOFF,np.diff(p)[r])
    known=feedback(src('known')[keep],json.loads((V9/'feedback.json').read_text())['coefs'])
    direct=np.clip(.24*np.load(SLATE/'slate_13.npy',mmap_mode='r')[keep,0].astype('f'),-.6,.6)
    post=np.clip(.30*np.load(V9/'response_train.npy',mmap_mode='r')[pos,2].astype('f'),-.5,.5)
    return np.load(V21/'offset.npy')[keep]+direct+.85*known+post

def train():
    split,rows,w,pos=query(13)
    q=np.r_[0,w.cumsum()]
    sample=Sample(q,load('train','labels')[pos])
    x=tensor(inputs(13))
    z=tensor(offset(pos))
    assert x.shape==(len(z),96) and len(z)==len(pos)
    sd=x[::31].float().std(0).clamp_min(.01)
    def fields(ix):return (x[ix].float()/sd).clamp(0,7)
    torch.manual_seed(SEEDS[0])
    ids=sample(12)
    t=torch.cat((z[ids][...,None],fields(ids)),2)
    m=(t[:,:1]-t[:,1:]).reshape(-1,97)
    del t
    coef=fit(m)
    print('Fit',len(rows),len(pos),'temperature',float(coef[0]),'norms',coef[1:].view(8,12).norm(dim=1).tolist(),flush=True)
    del m
    states=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=network(96)
        opt=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.045,fused=True)
        for ep in range(5):
            ids=sample(16)
            losses=[]
            for r in torch.randperm(len(ids),device='cuda').split(4096):
                ix=ids[r]
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):d=net(fields(ix)).squeeze(-1).float()
                pred=z[ix]*coef[0]+d
                loss=F.softplus(pred[:,1:]-pred[:,:1]).mean()+.012*d.square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.detach())
            opt.param_groups[0]['lr']*=.82
            print(seed,ep,torch.stack(losses).mean().item(),flush=True)
        states.append(net.eval().state_dict())
    torch.save(dict(sd=sd,coef=coef,states=states,source=digest(Path(__file__)),seeds=SEEDS),V25/'interest.pt')
    print('Peak GPU',torch.cuda.max_memory_allocated()/2**30,flush=True)

@torch.inference_mode()
def predict(day):
    ck=torch.load(V25/'interest.pt',map_location='cuda',weights_only=True)
    assert ck['source']==digest(Path(__file__))
    nets=[]
    for state in ck['states']:
        m=network(96)
        m.load_state_dict(state)
        nets.append(m.eval())
    def mlp(a):return sum(m(a).flatten() for m in nets)/len(nets)
    c=ck['coef']
    x=inputs(day)
    out=np.empty((len(x),6),'f')
    for start in range(0,len(x),200000):
        sl=slice(start,start+200000)
        a=(tensor(x[sl]).float()/ck['sd']).clamp(0,7)
        nop=a.clone()
        nop[:,:36]=0
        broad=a.clone()
        broad.reshape(-1,8,12)[:,:,6:]=0
        z=mlp(a)
        pred=torch.stack([a@c[1:],(a-nop)@c[1:],(a-broad)@c[1:],z-mlp(0*a[:1]),z-mlp(nop),z-mlp(broad)],1)
        out[sl]=(pred/c[0]).clamp(-.65,.65).cpu().numpy()
    assert np.isfinite(out).all()
    return out
if __name__=='__main__':
    if '--evaluate' not in sys.argv:train()
    for day in (14,15):
        a=predict(day)
        np.save(V25/f'pred_{day}.npy',a)
        print('Scored',day,len(a),flush=True)
