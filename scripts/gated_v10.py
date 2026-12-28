"""Constrain list adjustment to be zero without conditional return evidence."""
from pathlib import Path
import sys,json,time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.train_v10 import Score,V10,CACHE,V9,load,digest,sample,change,infer
from scripts.residual_tree import row_auc
W=V10/'gated'

def inputs(day,w,h):
    a=np.load(CACHE/f'slate_{day}.npy',mmap_mode='r')
    if len(a)!=np.sum(w):raise ValueError('Candidate mismatch')
    x=np.empty((len(a),16),np.float16)
    x[:,:13]=a[:,[0,1,2,6,7,9,13,17,4,5,11,15,19]]
    x[:,13]=np.repeat(np.log(w),w)
    x[:,14]=np.repeat(np.log1p(h),w)
    x[:,15]=np.repeat(w<=8,w)
    return x

class Gate(nn.Module):
    def __init__(self,scale):
        super().__init__()
        self.register_buffer('scale',scale)
        self.net=nn.Sequential(nn.Linear(16,48),nn.SiLU(),nn.Dropout(.18),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,8))
    def forward(self,x):
        x=(x.float()*self.scale).clamp(-6.,6.)
        d=x[...,:8]
        weight=self.net(torch.cat([d.abs(),x[...,8:]],dim=-1))
        return .14*(d*weight).sum(-1).clamp(-4.,4.)

def train():
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.manual_seed(430)
    torch.set_float32_matmul_precision('highest')
    rng=np.random.default_rng(430)
    b=Score(True)
    w=b.w; y=b.y; p=b.p
    x=torch.tensor(inputs(14,w,b.ctx[:,3]),device='cuda')
    z=torch.tensor(b.base,device='cuda')
    rows=np.flatnonzero(~b.late)
    held=np.flatnonzero(b.late)
    valid=np.flatnonzero(np.repeat(b.late,w))
    target=x[torch.as_tensor(valid,device='cuda')]
    a=x[torch.as_tensor(np.flatnonzero(np.repeat(~b.late,w))[::67],device='cuda')].float()
    scale=a.square().mean(0).sqrt().clamp_min(.001).reciprocal()
    net=Gate(scale).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02,fused=True)
    W.mkdir(exist_ok=False)
    cfg=dict(code=digest(Path(__file__)),source=digest(V9/'selection.json'),seed=430,day=14,cutoff=17,epochs=8)
    (W/'config.json').write_text(json.dumps(cfg,indent=2))
    ph=np.r_[0,w[held].cumsum()]
    best=-1.
    for ep in range(8):
        net.train()
        ix=sample(p,y,rng.permutation(rows),16,ep+317).reshape(-1,17)
        for q in torch.as_tensor(ix,device='cuda').split(4096):
            opt.zero_grad(set_to_none=True)
            pred=net(x[q])
            score=z[q]+pred
            loss=F.softplus(score[:,1:]-score[:,:1]).mean()+.003*pred.square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        opt.param_groups[0]['lr']*=.84
        delta=infer(net,target)
        d=row_auc(ph,y[valid],b.base[valid]+delta)-b.old[held]
        m=dict(epoch=ep+1,**change(b.ctx[held,1],d),cold=d[b.cold[held]].mean())
        print(m,flush=True)
        with (W/'metrics.jsonl').open('a') as f:f.write(json.dumps(m)+'\n')
        if d.mean()>best:
            best=d.mean()
            torch.save(net.state_dict(),W/'best.pth')
            (W/'best.json').write_text(json.dumps(m,indent=2))
            np.save(W/'late.npy',delta)
    net.load_state_dict(torch.load(W/'best.pth',weights_only=True))
    del x,z,b
    ptr=load('test','ptr')
    w=np.diff(ptr)
    use=w>2
    d=infer(net,inputs(15,w[use],load('test','ctx')[use,3]))
    np.save(W/'dev.npy',d)
    y=load('test','labels')
    old=np.load(V9/'recheck/scores.npy')
    orig=row_auc(ptr,y,old)
    assert abs(orig.mean()-.803919766616)<1e-9
    for scale in [.25,.5,.75,1.]:
        z=old.copy()
        z[np.repeat(use,w)]+=scale*d
        diff=row_auc(ptr,y,z)-orig
        print(scale,diff.mean(),diff[w>40].mean(),flush=True)
if __name__=='__main__':train()
