"""Fit a regularized residual to V9 on the earlier part of day 14."""
import numpy as np
from pathlib import Path
import json,sys,time
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.bench_v10 import V9,V10,CACHE,Score,load,sample,digest,change

def frame(day,split,ix,w,history):
    a=np.load(CACHE/f'slate_{day}.npy',mmap_mode='r')
    if len(a)!=len(ix) or len(a)!=w.sum():raise ValueError('Candidate mismatch')
    x=np.empty((len(a),32),np.float16)
    x[:,:20]=a
    prior=np.load(V9.parent/'v8/features'/f'evidence_{split}.npy',mmap_mode='r')
    for i in range(0,len(a),500000):
        sl=slice(i,i+500000)
        x[sl,20:28]=prior[ix[sl],:8]
    x[:,28]=np.repeat(np.log(w),w)
    x[:,29]=np.repeat(np.log1p(history),w)
    x[:,30]=np.repeat(w<=10,w)
    x[:,31]=np.repeat(history==0,w)
    assert np.isfinite(x).all()
    return x

def labeled_frame(b):
    rows=b.rows.copy()
    rows&=np.diff(load(b.split,'ptr'))>2
    return frame(b.day,b.split,np.flatnonzero(np.repeat(rows,np.diff(load(b.split,'ptr')))),
                 b.w[b.w>2],b.ctx[b.w>2,3])

class Calibrator(nn.Module):
    def __init__(self,scale):
        super().__init__()
        self.register_buffer('scale',scale)
        self.net=nn.Sequential(nn.Linear(32,64),nn.SiLU(),nn.Dropout(.18),nn.Linear(64,32),
                               nn.SiLU(),nn.Dropout(.12),nn.Linear(32,1))
        self.net[-1].weight.data.mul_(.05)
    def forward(self,x):
        x=(x.float()*self.scale).clamp(-6,6)
        return self.net(x).squeeze(-1).float()

@torch.no_grad()
def infer(net,x):
    net.eval()
    preds=[]
    for i in range(0,len(x),200000):
        z=torch.as_tensor(x[i:i+200000],device='cuda')
        preds.append(net(z).cpu().numpy())
    out=np.concatenate(preds)
    if not np.isfinite(out).all():raise ValueError('Nonfinite correction')
    return out

def train():
    torch.manual_seed(3003)
    np.random.seed(3003)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.12)
    b=Score(True)
    x=torch.tensor(labeled_frame(b),device='cuda')
    z=torch.tensor(b.base,device='cuda')
    rows=np.flatnonzero(~b.late)
    held=np.flatnonzero(b.late)
    val=np.flatnonzero(np.repeat(b.late,b.w))
    t=torch.tensor(val,device='cuda')
    col=x[torch.tensor(np.flatnonzero(np.repeat(~b.late,b.w))[::67],device='cuda')].float()
    scale=col.square().mean(0).sqrt().clamp_min(.005).reciprocal()
    net=Calibrator(scale).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.015,fused=True)
    out=V10/'conditional'
    out.mkdir(exist_ok=False)
    cfg=dict(seed=3003,training_rows=len(rows),held_rows=len(held),day=14,cutoff=17,epochs=8,
             code=digest(Path(__file__)),source=digest(V9/'selection.json'))
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    best=-1.
    for ep in range(8):
        start=time.monotonic()
        net.train()
        ix=sample(b.p,b.y,np.random.permutation(rows),16,ep+412).reshape(-1,17)
        for q in torch.as_tensor(ix,device='cuda').split(4096):
            opt.zero_grad(set_to_none=True)
            pred=net(x[q])
            score=z[q]+pred
            loss=F.softplus(score[:,1:]-score[:,:1]).mean()+.002*pred.square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
            opt.step()
        opt.param_groups[0]['lr']*=.86
        delta=np.zeros(len(b.base),np.float32)
        delta[val]=infer(net,x[t])
        from scripts.residual_tree import row_auc
        d=row_auc(b.p,b.y,b.base+delta)[held]-b.old[held]
        m=dict(epoch=ep+1,seconds=time.monotonic()-start,**change(b.ctx[held,1],d),
               peak=torch.cuda.max_memory_reserved()/2**30,cold=d[b.cold[held]].mean())
        print(m,flush=True)
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(m)+'\n')
        if d.mean()>best:
            best=d.mean()
            torch.save(net.state_dict(),out/'best.pth')
            (out/'best.json').write_text(json.dumps(m,indent=2))
    net.load_state_dict(torch.load(out/'best.pth',weights_only=True))
    del x,z,b
    dev=Score(False)
    d=infer(net,labeled_frame(dev))
    np.save(out/'dev.npy',d)
    info=[]
    for s in [.25,.5,.75,1.]:
        m=dev.apply(s*d,True)
        print(s,m,flush=True)
        info.append(dict(scale=s,**m))
    (out/'dev.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':train()
