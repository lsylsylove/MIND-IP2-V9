"""Jointly relearn V10–V12 with a single temporal offset and separated reader/list terms."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.evidence_v22 import STORE,R,V22,CACHE,selection,load,digest
from scripts.build_v10 import CACHE as SLATE
from scripts.train_offset_v21 import CUTOFF,tensor,Sample,fit,V21
from scripts.fit_v9 import feedback
from scripts.predict_v10 import indices
SEEDS=(2281,3739)
def src(name):
    path=STORE/f'{name}.npy'
    info=json.loads(path.with_suffix('.json').read_text())
    assert digest(path)==info['sha'] and digest(Path('scripts/evidence_v22.py'))==info['source']
    return np.load(path,mmap_mode='r')
def parts(day):
    split='train' if day<=14 else ('test' if day==15 else 'official_test')
    ctx,p=load(split,'ctx'),load(split,'ptr')
    rows=np.flatnonzero((ctx[:,2]//86400==day)&(np.diff(p)>2))
    w=np.diff(p)[rows]
    pos=indices(p,rows)
    q=np.r_[0,w.cumsum()]
    def read(path):return np.load(path,mmap_mode='r')
    mat=np.empty((len(pos),96),'f2')
    mat[:,:20]=read(SLATE/f'slate_{day}.npy')
    mat[:,20:38]=read(R/f'v9/response_{split}.npy')[pos]
    mat[:,38:56]=src('collab') if day==13 else read(CACHE/f'collab_{day}.npy')
    mat[:,56:74]=src('personal') if day==13 else read(R/f'v12/personal_{day}.npy')
    known=src('known') if day==13 else read(R/f'v9/known_{split}.npy')
    mat[:,74:83]=known if day<=14 else known[pos]
    mat[:,83:91]=read(R/f'v8/features/evidence_{split}.npy')[pos,:8]
    h=ctx[rows,3]
    mat[:,91:]=np.repeat(np.stack([np.log(w),np.log1p(h),w<=10,w>40,h==0],1),w,axis=0)
    for start in range(0,len(pos),500000):assert np.isfinite(mat[start:start+500000]).all()
    return ctx[rows],q,pos,mat

def fixed(x):
    fb=feedback(x[:,74:83],json.loads((R/'v9/feedback.json').read_text())['coefs'])
    direct=np.clip(.24*x[:,0].astype('f'),-.6,.6)
    prior=np.clip(.30*x[:,22].astype('f'),-.5,.5)
    return direct,fb,prior

class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.r=nn.Sequential(nn.Linear(96,96),nn.SiLU(),nn.Dropout(.22),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
        self.s=nn.Sequential(nn.Linear(33,48),nn.SiLU(),nn.Dropout(.25),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
    def forward(self,a):
        signal=a[...,20:83]
        support=torch.cat((a[...,:20],a[...,83:]),-1)
        def head(v):return self.r(torch.cat([v,support],-1)).squeeze(-1).float()
        reader=.5*(head(signal)-head(-signal))
        slate=self.s(support).squeeze(-1).float()
        return reader,slate

def train():
    ctx,p,pos,mat=parts(13)
    keep=ctx[:,2]<CUTOFF
    w=np.diff(p)
    mask=np.repeat(keep,w)
    sample=Sample(np.r_[0,w[keep].cumsum()],load('train','labels')[pos[mask]])
    direct,fb,prior=fixed(mat)
    z=tensor((np.load(V21/'offset.npy')+direct+.85*fb+prior)[mask])
    x=tensor(mat[mask])
    del mat
    sd=x[::53].float().square().mean(0).sqrt().clamp_min(.002)
    def features(ix):return (x[ix].float()/sd).clamp(-6,6)
    print('Joint fit',len(z),keep.sum(),flush=True)
    torch.manual_seed(2281)
    ids=sample(10)
    t=torch.cat([z[ids][...,None],features(ids)],2)
    m=(t[:,:1]-t[:,1:]).reshape(-1,97)
    coef=fit(m)
    print('Temperature',float(coef[0]),'L2',float(coef[1:].norm()),flush=True)
    del t,m
    states=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=Joint().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.0017,weight_decay=.035,fused=True)
        for ep in range(5):
            ids=sample(16)
            losses=[]
            for rows in torch.randperm(len(ids),device='cuda').split(4096):
                ix=ids[rows]
                opt.zero_grad(set_to_none=True)
                a=features(ix)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    reader,slate=net(a)
                logits=z[ix]*coef[0]+reader+slate
                loss=F.softplus(logits[:,1:]-logits[:,:1]).mean()+.008*(reader.square().mean()+slate.square().mean())
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.detach())
            opt.param_groups[0]['lr']*=.82
            print(seed,ep,torch.stack(losses).mean().item(),flush=True)
        states.append(net.eval().state_dict())
    ck=dict(states=states,sd=sd,coef=coef,code=digest(Path(__file__)),seeds=SEEDS,cutoff=CUTOFF)
    torch.save(ck,V22/'joint.pt')
    print('Max allocation GiB',torch.cuda.max_memory_allocated()/2**30,flush=True)
@torch.inference_mode()
def infer(x):
    ck=torch.load(V22/'joint.pt',map_location='cuda',weights_only=True)
    assert ck['code']==digest(Path(__file__)) and ck['cutoff']==CUTOFF
    nets=[]
    for state in ck['states']:
        net=Joint().cuda()
        net.load_state_dict(state)
        nets.append(net.eval())
    c=ck['coef']
    out=np.zeros((len(x),5),'f')
    for start in range(0,len(x),200000):
        sl=slice(start,start+200000)
        a=(tensor(x[sl]).float()/ck['sd']).clamp(-6,6)
        n=a.clone()
        n[:,[0,1,2,6,7,8,9,12,13,16,17]]=0
        r,s=torch.stack([torch.stack(net(a)) for net in nets]).mean(0)
        prev=torch.stack([net.s(torch.cat((n[:,:20],n[:,83:]),1)).flatten() for net in nets]).mean(0)
        lr=a[:,20:83]@c[21:84]
        ls=(a-n)@c[1:]
        out[sl]=(torch.stack([r,s-prev,lr,ls,s],1)/c[0]).clamp(-.55,.55).cpu().numpy()
    assert np.isfinite(out).all()
    return out

if __name__=='__main__':
    if '--evaluate' not in sys.argv:train()
    for d in (14,15):
        ctx,p,pos,mat=parts(d)
        np.save(V22/f'pred_{d}.npy',infer(mat))
        np.save(V22/f'fixed_{d}.npy',np.stack(fixed(mat),1))
        print('Saved',d,len(ctx),len(pos),flush=True)
        del mat
