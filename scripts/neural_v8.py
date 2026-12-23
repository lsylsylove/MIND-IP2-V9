"""Fit a compact slate-wise residual to earlier-only, out-of-time neural logits."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.build_v8 import ROOT,OUT,load,digest
from scripts.score_v6 import full_metrics,dev_scores
from scripts.residual_tree import row_auc
from scripts.compare_transfer import change
from src.context_ranker import pair_loss,list_loss

COLS={'exposure':[0,1,5,6,7,8,12,13,14,15], 'affinity':[4,5,6,7,12,13,14,15],
      'audience':[3,10,12,14,17,19,22], 'containment':[1,2,3,10],
      'omission':[1,3,4,7,8,10,13], 'revisit':[1,2,5,7,8,10,11,14,15],
      'calibrated':list(range(16)), 'evidence':list(range(32))}


class Data:
    def __init__(self,split,rows,base,cols=COLS,device='cuda'):
        p=load(split,'ptr')
        self.rows=rows
        self.ctx=load(split,'ctx')[rows]
        self.w=np.diff(p)[rows]
        self.ptr=np.r_[0,self.w.cumsum()]
        self.pos=np.repeat(p[rows]-self.ptr[:-1],self.w)+np.arange(self.ptr[-1])
        self.base=base[self.pos]
        self.device=device
        def tensor(a):return torch.as_tensor(a,device=device)
        self.offset=tensor(self.ptr[:-1])
        self.width=tensor(self.w)
        self.userlen=tensor(self.ctx[:,3])
        self.score=tensor(self.base)
        self.y=None
        if split!='official_test':
            self.labels=load(split,'labels')[self.pos]
            self.y=tensor(self.labels).bool()
        self.x=torch.empty((len(self.pos),sum(map(len,cols.values()))),device=device,dtype=torch.float16)
        k=0
        index=tensor(self.pos)
        for name,idx in cols.items():
            a=(np.load(OUT/'features'/f'{name}_{split}.npy',mmap_mode='r') if name in ('calibrated','evidence') else load(split,name))
            if a.shape[0]!=p[-1]: raise ValueError(name)
            columns=tensor(idx)
            for start in range(0,len(self.pos),1600000):
                stop=min(start+1600000,len(self.pos))
                sl=slice(start,stop)
                lo,hi=int(self.pos[start]),int(self.pos[stop-1])+1
                if hi-lo<12000000:
                    block=tensor(a[lo:hi].copy()).index_select(0,index[sl]-lo)
                else:
                    block=tensor(a[self.pos[sl]])
                self.x[sl,k:k+len(idx)]=block.index_select(1,columns)
            print('Loaded',name,flush=True)
            k+=len(idx)
        self.groups=[]
        low=0
        for high in [8,16,24,32,48,64,80,96,128,160,192,256,320]:
            ix=np.flatnonzero((self.w>low)&(self.w<=high))
            if len(ix): self.groups.append((high,tensor(ix)))
            low=high
        if sum(len(i) for _,i in self.groups)!=len(rows): raise ValueError('Incomplete groups')
        print('Loaded',split,self.x.shape,'GiB',round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)

    def batches(self,shuffle):
        groups=[]
        for w,r in self.groups:
            if shuffle:r=r[torch.randperm(len(r),device=self.device)]
            groups.extend((w,part) for part in r.split(min(2048,115000//w)))
        if shuffle:np.random.shuffle(groups)
        for w,ix in groups:
            col=torch.arange(w,device=self.device)
            mask=col[None,:]<self.width[ix,None]
            pos=(self.offset[ix,None]+col).masked_fill(~mask,0)
            yield pos,mask,self.x[pos],self.score[pos],self.userlen[ix],self.y[pos]&mask if self.y is not None else None

class Correction(nn.Module):
    def __init__(self,mean,std,drop=.2):
        super().__init__()
        self.register_buffer('mean',mean)
        self.register_buffer('scale',std.clamp_min(.02).reciprocal())
        self.local=nn.Sequential(nn.Linear(2*len(mean)+7,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(drop),nn.Linear(96,64),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Dropout(drop),nn.Linear(64,1))
        nn.init.zeros_(self.head[-1].bias)
        nn.init.normal_(self.head[-1].weight,std=.01)
    def forward(self,x,mask,score,history):
        x=((x.float()-self.mean)*self.scale).clamp(-5,5)
        width=mask.sum(1,keepdim=True).float()
        weights=mask.float()/width
        def pool(a):
            return (a*weights[:,:,None]).sum(1,keepdim=True)
        center=score-(score*weights).sum(1,keepdim=True)
        scale=(center.square()*weights).sum(1,keepdim=True).add(.01).sqrt()
        peak=score.masked_fill(~mask,-1e8).amax(1,keepdim=True)
        side=torch.stack(torch.broadcast_tensors(center,center/scale,score-peak,scale,width.log()/4,
                             history[:,None].float().log1p()/4,(history[:,None]==0).float()),-1)
        hidden=self.local(torch.cat([x,x-pool(x),side],-1))
        output=self.head(torch.cat([hidden,pool(hidden).expand_as(hidden)],-1)).squeeze(-1).float()
        return output-(output*weights).sum(1,keepdim=True)


@torch.inference_mode()
def predict(net,data):
    net.eval()
    delta=torch.full((len(data.pos)+1,),torch.nan,device=data.device)
    for pos,mask,x,base,h,_ in data.batches(False):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=data.device=='cuda'):
            z=net(x,mask,base,h)
        delta.scatter_(0,pos.masked_fill(~mask,len(data.pos)).flatten(),z.flatten())
    if not delta[:-1].isfinite().all():raise ValueError('Missing predictions')
    return delta[:-1].cpu().numpy()

def fit(args):
    out=OUT/args.run
    out.mkdir(exist_ok=False)
    cfg=dict(**vars(args),features=COLS,source=digest(ROOT/'early.npy'))
    assert cfg['source']==json.loads((ROOT/'early.json').read_text())['sha256']
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    early=np.load(ROOT/'early.npy')
    days=load('train','ctx')[:,2]//86400
    w=np.diff(load('train','ptr'))
    rows=np.flatnonzero((days>=12)&(days<=args.until)&(w>2))
    train=Data('train',rows,early)
    if args.until==14:
        dev=Data('test',np.flatnonzero(np.diff(load('test','ptr'))>2),dev_scores())
        ref=np.load(ROOT.parent/'v7_selected/recheck/scores.npy')[dev.pos]
        nn6=np.load(ROOT.parent/'fusion_revisit_v6/dev.npy')[dev.pos]
        start=.6*dev.base+.4*nn6
    else:
        dev=Data('train',np.flatnonzero((days==14)&(w>2)),early)
        start=dev.base
        ref=start+np.load(ROOT.parent/'v7_return_calibration/learned/train_delta.npy')
    old=row_auc(dev.ptr,dev.labels,ref)
    sample=train.x[::53].float()
    net=Correction(sample.mean(0),sample.std(0),args.dropout).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02,fused=True)
    best=-1.
    print('Reference',old.mean(),flush=True)
    for ep in range(args.epochs):
        net.train()
        clock=time.monotonic()
        total=torch.zeros((),device='cuda')
        count=0
        for step,(pos,mask,x,base,h,y) in enumerate(train.batches(True),1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=net(x,mask,base,h)
                score=base+z
                loss=.85*pair_loss(score,y,mask)+.15*list_loss(score,y,mask)+.001*(z.square()*mask).sum()/mask.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total+=loss.detach()*len(h)
            count+=len(h)
            if step==1 or step%250==0: print(ep+1,step,count,round(total.item()/count,6),int(count/(time.monotonic()-clock)),'rows/s',flush=True)
        assert count==len(rows)
        opt.param_groups[0]['lr']*=.78
        delta=predict(net,dev)
        primary=.7 if args.until==14 else 1.
        updated=row_auc(dev.ptr,dev.labels,start+primary*delta)
        d=updated-old
        report=dict(epoch=ep+1,auc=updated.mean(),**change(dev.ctx[:,1],d),wide=d[dev.w>40].mean(),
                  empty=d[dev.ctx[:,3]==0].mean(),peak_gib=torch.cuda.max_memory_reserved()/2**30)
        print(json.dumps(report),flush=True)
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(report)+'\n')
        if updated.mean()>best:
            best=updated.mean()
            np.save(out/'delta.npy',delta)
            torch.save(net.state_dict(),out/'best.pth')
            (out/'best.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--seed',type=int,default=72)
    p.add_argument('--until',type=int,choices=[12,13,14],default=12)
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--dropout',type=float,default=.2)
    fit(p.parse_args())
