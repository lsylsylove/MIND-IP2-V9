"""Out-of-time click estimators given the prior page and a completed revisit."""
import sys,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.retention_v13 import inputs, V13, ROOT, digest, load, priors

def blocks(ctx,p,c,prev,off,obs,match,neural,first,last):
    # Both pages must be inside the indicated interval. Return time defines availability.
    d=ctx[:,2]//86400
    rows=np.flatnonzero((prev>=0)&(d[prev]>=first)&(d<=last))
    if not len(rows):raise ValueError('No completed visits')
    src=prev[rows]
    assert np.all(ctx[rows,2]>ctx[src,2])
    w=np.diff(off)[rows]
    ptr=np.r_[0,w.cumsum()]
    assert np.array_equal(np.diff(p)[src],w)
    local=np.arange(ptr[-1])-np.repeat(ptr[:-1],w)
    a=np.repeat(p[src],w)+local
    j=np.repeat(off[rows],w)+local
    v=neural[a].astype('f')
    z=obs[j].copy()
    keep=z[:,3]
    b=ptr[:-1]
    def rep(x):return np.repeat(x,w)
    def avg(x):return rep(np.add.reduceat(x,b)/w)
    ctr=v-avg(v)
    margin=v-rep(np.maximum.reduceat(v,b))
    soft=np.exp(margin)
    soft/=rep(np.add.reduceat(soft,b))
    raw=np.load(ROOT/'structural/pred.npy',mmap_mode='r')[j]
    def logit(x):
        x=x.clip(.00001,.99999)
        return np.log(x/(1-x))
    main=[np.log1p(z[:,0]),np.log(z[:,1]),np.log(z[:,2]),z[:,7],z[:,8],
          np.log1p(z[:,5]),np.log1p(z[:,6]),rep(np.log1p(ctx[src,3])),
          ctr,margin,np.sqrt(avg(ctr*ctr)),np.log(soft.clip(1.e-9)),soft,rep(np.maximum.reduceat(soft,b)),
          rep(np.add.reduceat(soft*soft,b)),rep(ctx[src,2]%86400)/86400.]
    post=[keep,logit(raw),raw,np.log1p(z[:,9]),*list(z[:,10:13].T),
          *list(np.log1p(z[:,13:16]).T),rep(np.add.reduceat(raw,b)),rep(np.maximum.reduceat(raw,b)),
          rep(np.add.reduceat(raw*raw,b)),rep(np.add.reduceat(keep*soft,b)),
          rep(np.maximum.reduceat(soft*(1-keep),b)),rep(np.add.reduceat(soft*raw,b))]
    x=np.empty((len(j),52),np.float32)
    x[:,:16]=np.stack(main,1)
    x[:,16:32]=np.stack(post,1)
    x[:,32:]=match[j]
    if not np.isfinite(x).all():raise ValueError('Invalid model features')
    return x,j,a,rows,ptr

class Posterior(nn.Module):
    def __init__(self,mu,scale):
        super().__init__()
        self.register_buffer('mu',mu)
        self.register_buffer('scale',scale)
        def head(n):
            return nn.Sequential(nn.Linear(n,96),nn.SiLU(),nn.Dropout(.08),
                 nn.Linear(96,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        self.parts=nn.ModuleList([head(n) for n in (16,32,52)])
    def forward(self,x):
        h=((x-self.mu)*self.scale).clamp(-7,7)
        return torch.cat([module(h[:,:size]) for module,size in zip(self.parts,(16,32,52))],1)-3.

def frame(hidden=False):
    src=inputs(hidden)
    f=V13/('matches_all.npy' if hidden else 'matches.npy')
    meta=json.loads(f.with_suffix('.json').read_text())
    assert meta['sha256']==digest(f) and meta['cpp']==digest(Path('src/retention_v13.cpp'))
    assert meta['script']==digest(Path('scripts/retention_v13.py'))
    matches=np.load(f,mmap_mode='r')
    spec=json.loads((ROOT/'early.json').read_text())
    assert spec['last_day']==11 and not spec['ip2'] and spec['sha256']==digest(ROOT/'early.npy')
    neural=np.concatenate([np.load(ROOT/'early.npy')]+[priors(s)[0] for s in (['test','official_test'] if hidden else ['test'])])
    assert len(neural)==len(src[2])
    return (*src,matches,neural)

@torch.inference_mode()
def predict(net,x):
    net.eval()
    return torch.cat([net(a).sigmoid() for a in x.split(65536)]).cpu().numpy()

def train(data,seed):
    f=V13/f'posterior_{seed}.pt'
    if f.exists():raise FileExistsError(f)
    torch.manual_seed(seed)
    x,_,a,r,_=blocks(*data,12,13)
    y=load('train','labels')
    z,_,b,_,_=blocks(*data,14,14)
    print('Fit',seed,len(r),x.shape,'eval',z.shape,flush=True)
    X=torch.as_tensor(x,device='cuda')
    Y=torch.as_tensor(y[a],device='cuda').float()
    Z=torch.as_tensor(z,device='cuda')
    target=y[b,None].astype('f')
    net=Posterior(X.mean(0),X.std(0).clamp_min(.005).reciprocal()).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.005,fused=True)
    history=[]
    for ep in range(12):
        t=time.monotonic()
        net.train()
        for ix in torch.randperm(len(X),device='cuda').split(16384):
            opt.zero_grad(set_to_none=True)
            score=net(X[ix])
            loss=F.binary_cross_entropy_with_logits(score,Y[ix,None].expand_as(score))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        opt.param_groups[0]['lr']*=.86
        prob=predict(net,Z).clip(1.e-7,1-1.e-7)
        ce=-(target*np.log(prob)+(1-target)*np.log1p(-prob)).mean(axis=0,dtype='d')
        brier=np.mean((prob-target)**2,axis=0,dtype='d')
        history.append(dict(epoch=ep+1,ce=ce.tolist(),brier=brier.tolist()))
        print(seed,ep+1,ce.round(7),brier.round(7),round(time.monotonic()-t,2),flush=True)
    torch.save(net.state_dict(),f)
    cfg=dict(seed=seed,code=digest(Path(__file__)),weights=digest(f),last_day=13,diagnostic=history)
    f.with_suffix('.json').write_text(json.dumps(cfg,indent=2))

def restore(seed):
    f=V13/f'posterior_{seed}.pt'
    meta=json.loads(f.with_suffix('.json').read_text())
    assert meta['code']==digest(Path(__file__)) and meta['weights']==digest(f) and meta['last_day']==13
    state=torch.load(f,map_location='cuda',weights_only=True)
    net=Posterior(state['mu'],state['scale']).cuda()
    net.load_state_dict(state)
    return net.eval()

SEEDS=[2308,1729]
def run(hidden=False):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.16)
    data=frame(hidden)
    if not hidden:
        for seed in SEEDS:train(data,seed)
    models=[restore(seed) for seed in SEEDS]
    ctx,p,c,prev,off,obs,match,neural=data
    path=V13/('posterior_all.npy' if hidden else 'posterior.npy')
    if path.exists():raise FileExistsError(path)
    out=np.zeros((len(obs),3),dtype='f')
    # Include cross-midnight transitions by taking subsets of destination rows.
    for d in range(14,23 if hidden else 16):
        ok=(ctx[:,2]//86400==d)&(prev>=0)&(ctx[prev,2]//86400>=14)
        tmp=prev.copy()
        tmp[~ok]=-1
        x,j,a,rows,_=blocks(ctx,p,c,tmp,off,obs,match,neural,14,d)
        X=torch.as_tensor(x,device='cuda')
        out[j]=sum(predict(net,X) for net in models)/len(models)
        print('Predicted',d,len(rows),len(j),out[j].mean(0,dtype='d'),flush=True)
        del X,x
    if hidden:
        dev=np.load(V13/'posterior.npy')
        np.testing.assert_allclose(out[:len(dev)],dev,atol=1.e-6,rtol=0)
    np.save(path,out)
    print('Peak GiB',torch.cuda.max_memory_reserved()/2**30,flush=True)

if __name__=='__main__':run('--hidden' in sys.argv)
