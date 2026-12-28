"""Train reader-dependent adjustments on early day 14, evaluate on late 14 and dev."""
import sys,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.bench_v11 import Eval,V10,V11,CACHE,digest,load
from scripts.train_v10 import infer,sample

def inputs(day,w,h):
    a=np.load(CACHE/f'collab_{day}.npy',mmap_mode='r')
    if len(a)!=sum(w) or np.any(w<=2):raise ValueError('Misaligned response')
    x=np.empty((len(a),24),np.float16)
    x[:,:18]=a
    x[:,18]=np.repeat(np.log(w),w)
    x[:,19]=np.repeat(np.log1p(h),w)
    x[:,20]=np.repeat(h<=4,w)
    x[:,21]=np.repeat(w<=10,w)
    x[:,22]=np.repeat(w>40,w)
    x[:,23]=np.repeat(h>50,w)
    return x

class Reader(nn.Module):
    def __init__(self,scale):
        super().__init__()
        self.register_buffer('scale',scale)
        self.net=nn.Sequential(nn.Linear(24,48),nn.SiLU(),nn.Dropout(.25),nn.Linear(48,24),
                               nn.SiLU(),nn.Dropout(.15),nn.Linear(24,1))
    def forward(self,x):
        x=(x.float()*self.scale).clamp(-6.,6.)
        # Antisymmetric residual: zero for an article with no accumulated evidence.
        a=x[...,:18]
        v=torch.cat([-a,x[...,18:]],-1)
        return .5*(self.net(x)-self.net(v)).squeeze(-1).float()

def both(b):
    return inputs(b.day,b.w[b.w>2],b.ctx[b.w>2,3])

def fit(b,seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    out=V11/f'net{seed}'
    out.mkdir(exist_ok=False)
    start=time.monotonic()
    x=torch.as_tensor(both(b),device='cuda')
    z=torch.as_tensor(b.z,device='cuda')
    rows=np.flatnonzero(~b.val)
    val=torch.as_tensor(np.flatnonzero(b.mask),device='cuda')
    held=x[val]
    col=x[torch.as_tensor(np.flatnonzero(~b.mask)[::43],device='cuda')].float()
    scale=col.square().mean(0).sqrt().clamp_min(.002).reciprocal()
    net=Reader(scale).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02,fused=True)
    cfg=dict(seed=seed,train_rows=len(rows),val_rows=int(b.val.sum()),cutoff='14 17:00',
             train_code=digest(Path(__file__)),spectral=digest(V11/'spectral.npz'),base=digest(V10/'selection.json'))
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    best=-np.inf
    for ep in range(8):
        net.train()
        ix=sample(b.p,b.y,rng.permutation(rows),16,ep+seed).reshape(-1,17)
        for q in torch.as_tensor(ix,device='cuda').split(4096):
            opt.zero_grad(set_to_none=True)
            pred=net(x[q])
            score=z[q]+pred
            loss=F.softplus(score[:,1:]-score[:,:1]).mean()+.005*pred.square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
            opt.step()
        opt.param_groups[0]['lr']*=.86
        delta=infer(net,held)
        m=dict(epoch=ep+1,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_reserved()/2**30,
               **b.measure(np.clip(delta,-.55,.55)))
        print('epoch',seed,ep+1,*(round(m[k],6) for k in ('delta','auc','mrr','peak','seconds')),flush=True)
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(m)+'\n')
        if m['delta']>best:
            best=m['delta']
            torch.save(net.state_dict(),out/'best.pth')
            np.save(out/'late.npy',delta)
            (out/'best.json').write_text(json.dumps(m,indent=2))

def restore(seed):
    out=V11/f'net{seed}'
    cfg=json.loads((out/'config.json').read_text())
    assert cfg['train_code']==digest(Path(__file__)) and cfg['base']==digest(V10/'selection.json')
    assert cfg['spectral']==digest(V11/'spectral.npz')
    state=torch.load(out/'best.pth',map_location='cuda',weights_only=True)
    net=Reader(state['scale']).cuda()
    net.load_state_dict(state)
    return net.eval()

def train():
    b=Eval(14)
    for seed in [8129,2163]:fit(b,seed)
    del b
    dev=Eval(15)
    x=both(dev)
    for seed in [8129,2163]:
        pred=infer(restore(seed),x)
        np.save(V11/f'net{seed}/dev.npy',pred)
        for alpha in [.25,.5,1.]:
            r=dev.measure(np.clip(alpha*pred,-.55,.55))
            print('dev',seed,alpha,r['delta'],r['cold'],r['late'],flush=True)

if __name__=='__main__':train()
