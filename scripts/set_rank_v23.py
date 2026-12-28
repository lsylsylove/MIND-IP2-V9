"""Learn a permutation-invariant aggregation of prior responses from ranking loss."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import json,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.events_v23 import V23,STORE,STRIDE,ROOT,WARM,V14,load,digest
from scripts.unify_v22 import V21,R,Sample,CUTOFF,tensor,indices,src,feedback,SLATE
K=48
SEEDS=(2399,9311)

def fetch(name,d):
    path=STORE/f'{name}_{d}.npy'
    cfg=json.loads(path.with_suffix('.json').read_text())
    assert cfg['sha']==digest(path) and cfg['code']==digest(Path('scripts/events_v23.py')) and cfg['data']==digest(Path('scripts/posterior_v13.py'))
    return np.load(path,mmap_mode='r')

def bounds(keys,query,k=K):
    # Timestamps tied at the left edge of a full buffer are either all in or all out.
    stop=torch.searchsorted(keys,query)
    lower=torch.searchsorted(keys,query.clamp_min(0)-6*3600)
    edge=(stop-k-1).clamp_min(0)
    left=torch.where(stop>k,torch.searchsorted(keys,keys[edge],right=True),0)
    return torch.maximum(left,lower),stop

class Stream:
    def __init__(self,day,training=False,stats=None):
        self.day=day
        split='train' if day<=14 else ('test' if day==15 else 'official_test')
        splits=['train','test','official_test'][:1+(day>=15)+(day>15)]
        ctx,p,c=[load(split,k) for k in ('ctx','ptr','cand')]
        rows=np.flatnonzero((ctx[:,2]//86400==day)&(np.diff(p)>2)&((ctx[:,2]<CUTOFF) if training else True))
        if training:assert day==13 and stats is None
        w=np.diff(p)[rows]
        q=np.r_[0,w.cumsum()]
        self.q=q
        self.pos=pos=indices(p,rows)
        self.rows=rows
        # Dataset row indices map to the concatenation used for recording completed events.
        allctx=np.concatenate([load(s,'ctx') for s in splits])
        prof=np.concatenate([np.load(R/f'v9/profiles_{s}.npy',mmap_mode='r') for s in splits])
        readers=np.r_[rows+(len(allctx)-len(ctx)),np.concatenate([fetch('source',d) for d in [day-1,day]])]
        ev=lambda name:np.concatenate([fetch(name,d) for d in [day-1,day]])
        key=ev('key')
        data=ev('event')
        assert len(data)==len(key) and len(readers)==len(key)+len(rows)
        if training:
            keep=key%STRIDE<CUTOFF
            readers=np.r_[readers[:len(rows)],readers[len(rows):][keep]]
            key=key[keep]
            data=data[keep]
        u,idx=np.unique(readers,return_inverse=True)
        self.profiles=tensor(prof[u].astype('f2'))
        del prof
        self.uid=tensor(allctx[u,1])
        self.reader=tensor(idx[:len(rows)].astype('i'))
        order=torch.argsort(tensor(key),stable=True)
        self.keys=tensor(key)[order]
        self.source=tensor(idx[len(rows):].astype('i'))[order]
        self.event=tensor(data)[order]
        if training:
            a=self.event[::13].float()
            stats=(a.mean(0),a.std(0).clamp_min(.005))
        self.stats=stats
        self.event=((self.event.float()-stats[0])/stats[1]).clamp(-5,5).half()
        self.time=tensor(ctx[rows,2])
        self.owner=tensor(np.repeat(np.arange(len(w),dtype='i'),w))
        query=tensor(c[pos]).long()*STRIDE+self.time[self.owner]
        self.lo,self.hi=bounds(self.keys,query)
        assert ((self.hi-self.lo>=0)&(self.hi-self.lo<=K)).all()
        path=ROOT/'early.npy' if day<=14 else (WARM/'dev.npy' if day==15 else V14/'early_official_test.npy')
        z=np.load(path,mmap_mode='r')[pos]
        diff=(z-np.repeat(np.add.reduceat(z,q[:-1])/w,w)).astype('f')
        mx=z-np.repeat(np.maximum.reduceat(z,q[:-1]),w)
        h=ctx[rows,3]
        self.context=tensor(np.stack([np.log(w/30.),np.log1p(h)/2.-1.,h==0,w>40,w<=10],1).astype('f'))
        self.local=tensor(np.stack([diff,mx*.3,np.exp(mx)],1))
        self.shift=torch.arange(K,0,-1,device='cuda')
        print('Built',day,len(rows),len(pos),'window count',float((self.hi-self.lo).float().mean()),flush=True)

    def inputs(self,ix):
        row=self.owner[ix]
        r=self.reader[row]
        j=self.hi[ix,None]-self.shift
        good=j>=self.lo[ix,None]
        j=j.clamp_min_(0)
        earlier=self.source[j]
        good=good&(self.uid[earlier]!=self.uid[r,None])
        age=(self.time[row,None]-(self.keys[j]%STRIDE)).float().clamp(0,21600)
        prev=self.profiles[earlier]
        vec=self.profiles[r]
        sim=torch.bmm(prev,vec[:,:,None]).squeeze(-1).float()
        side=torch.cat((self.local[ix],self.context[row]),1)
        extra=torch.stack([age.log1p()*.25-1.5,torch.exp(-age/1800),sim,sim.square()],-1)
        return self.event[j],extra,side,good

class SetNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Sequential(nn.Linear(56,48),nn.SiLU(),nn.Linear(48,24),nn.Tanh())
        self.readout=nn.Sequential(nn.Linear(80,80),nn.SiLU(),nn.Dropout(.22),nn.Linear(80,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,x,aux,side,mask):
        h=self.embed(torch.cat((x,aux.to(x.dtype)),-1)).float()
        w=mask.float()
        # Summation over prior observations only. No reduction over queries.
        weights=torch.stack((w,w*aux[...,1],w*aux[...,2]),1)
        summary=torch.bmm(weights,h)/torch.sqrt(weights.square().sum(-1,keepdim=True)+3.)
        s=summary.flatten(1)
        out=self.readout(torch.cat((s,side),1)).flatten().float()
        ref=self.readout(torch.cat((s*0,side),1)).flatten().float()
        return out,ref

def train():
    data=Stream(13,True)
    ctx,p=load('train','ctx'),load('train','ptr')
    rows=np.flatnonzero((np.diff(p)>2)&(ctx[:,2]//86400==13))
    keep=np.repeat(ctx[rows,2]<CUTOFF,np.diff(p)[rows])
    np.testing.assert_array_equal(indices(p,rows)[keep],data.pos)
    y=load('train','labels')[data.pos]
    sample=Sample(data.q,y)
    direct=np.clip(.24*np.load(SLATE/'slate_13.npy',mmap_mode='r')[keep,0].astype('f'),-.6,.6)
    known=feedback(src('known')[keep],json.loads((R/'v9/feedback.json').read_text())['coefs'])
    prior=np.clip(.30*np.load(R/'v9/response_train.npy',mmap_mode='r')[data.pos,2].astype('f'),-.5,.5)
    offset=tensor(np.load(V21/'offset.npy')[keep]+direct+.85*known+prior)
    states=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=SetNet().cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.04,fused=True)
        for epoch in range(5):
            start=time.monotonic()
            losses=[]
            draws=sample(6)
            for block in torch.randperm(len(draws),device='cuda').split(4096):
                ix=draws[block]
                batch=data.inputs(ix.flatten())
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out,ref=model(*batch)
                delta=(out-ref).view_as(ix)
                z=.96*offset[ix]+delta
                loss=F.softplus(z[:,1:]-z[:,:1]).mean()+.01*delta.square().mean()+.002*ref.square().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.detach())
            opt.param_groups[0]['lr']*=.82
            print(seed,epoch,float(torch.stack(losses).mean()),'seconds',round(time.monotonic()-start,2),'peak',round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
        states.append(model.eval().state_dict())
        torch.save(dict(stats=data.stats,states=states,seeds=SEEDS,code=digest(Path(__file__)),cutoff=CUTOFF),V23/'set.pt')

@torch.inference_mode()
def predict(day):
    cfg=torch.load(V23/'set.pt',map_location='cuda',weights_only=True)
    assert cfg['code']==digest(Path(__file__)) and len(cfg['states'])==len(SEEDS)
    models=[]
    for state in cfg['states']:
        net=SetNet().cuda()
        net.load_state_dict(state)
        models.append(net.eval())
    data=Stream(day,stats=cfg['stats'])
    scores=np.zeros((len(data.pos),2),'f')
    for start in range(0,len(scores),32768):
        end=min(len(scores),start+32768)
        args=data.inputs(torch.arange(start,end,device='cuda'))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out,ref=torch.stack([torch.stack(net(*args)) for net in models]).mean(0)
        scores[start:end]=torch.stack([out-ref,out],1).clamp(-.6,.6).cpu().numpy()
    assert np.isfinite(scores).all()
    return scores
if __name__=='__main__':
    if '--evaluate' not in sys.argv:train()
    for day in [14,15]:
        a=predict(day)
        np.save(V23/f'pred_{day}.npy',a)
        print('Scored',day,np.percentile(a[::127],[1,50,99],axis=0),flush=True)
