"""Fit residual click ranking against a full, frozen temporal V16 score."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import softplus
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.day13_v21 import selection,V21,load,digest
from scripts.control_v21 import cached,V16
from scripts.controlled_response_v15 import tensor,network
from scripts.rank_pairs_v16 import Sample
from scripts.rank_kernel_v18 import inputs as kernel
from scripts.rank_resize_v19 import inputs as resize
from scripts.rank_hazard_v20 import inputs as hazard

CUTOFF=13*86400+16*3600
SEEDS=(2129,8153)
ALPHAS=(.25,.5,.85)
def group(width):
    return (width>10).astype('int64')+(width>40).astype('int64')

def fit(m,prior=None):
    reg=torch.full((m.shape[1],),.015 if prior is None else .035,device=m.device)
    reg[0]=0
    if prior is None:
        prior=torch.zeros_like(reg)
        prior[0]=1.
    c=prior.clone()
    for _ in range(7):
        prob=torch.sigmoid(-(m@c))
        grad=reg*(c-prior)-m.T@prob/len(prob)
        hess=torch.diag(reg)+m.T@(m*(prob*(1-prob))[:,None])/len(prob)
        c-=torch.linalg.solve(hess,grad)
    assert c.isfinite().all() and c[0]>0
    return c

def train():
    torch.manual_seed(SEEDS[0])
    rows,p,pos=selection(13)
    keep=load('train','ctx')[rows,2]<CUTOFF
    w=np.diff(p)
    mask=np.repeat(keep,w)
    w=w[keep]
    q=np.r_[0,w.cumsum()]
    sample=Sample(q,load('train','labels')[pos[mask]])
    z=tensor(np.load(V21/'offset.npy')[mask])
    assert len(z)==q[-1] and z.isfinite().all()
    x=torch.empty((len(z),96),device='cuda',dtype=torch.float16)
    for i,k in enumerate((18,19,20)):
        a=cached(k)
        assert a.shape==(len(pos),32)
        x[:,i*32:(i+1)*32]=tensor(a[mask])
    print('Training',len(w),len(z),'group counts',np.bincount(group(w)),flush=True)
    scale=x[::41].float().square().mean(0).sqrt().clamp_min(.002)
    def features(ids):return (x[ids].float()/scale).clamp(-6,6)
    ids=sample(8)
    t=torch.cat((z[ids][...,None],features(ids)),2)
    m=(t[:,:1]-t[:,1:]).reshape(-1,97)
    del ids,t
    c=fit(m)
    groups=tensor(group(w))
    local=torch.stack([fit(m[groups.repeat_interleave(8)==g],c) for g in range(3)])
    print('Temperature',c[0].item(),local[:,0].tolist(),'norms',c[1:].reshape(3,32).norm(dim=1).tolist())
    del m
    torch.cuda.empty_cache()
    states=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=network(96)
        opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.04,fused=True)
        for ep in range(5):
            ids=sample(16)
            losses=[]
            for r in torch.randperm(len(ids),device='cuda').split(4096):
                ix=ids[r]
                opt.zero_grad(set_to_none=True)
                a=features(ix)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    d=model(a).squeeze(-1).float()
                pred=z[ix]*local[groups[r],:1]+d
                loss=softplus(pred[:,1:]-pred[:,:1]).mean()+.012*d.square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.detach())
            opt.param_groups[0]['lr']*=.82
            print(seed,ep,torch.stack(losses).mean().item(),flush=True)
        states.append(model.eval().state_dict())
    torch.save(dict(coef=c,local=local,scale=scale,states=states,seeds=SEEDS,cutoff=CUTOFF,
                source=digest(Path(__file__)),offset=digest(V21/'offset.npy')),V21/'model.pt')
    print('Peak CUDA GiB',torch.cuda.max_memory_allocated()/2**30,flush=True)

@torch.inference_mode()
def predict(day,w):
    ck=torch.load(V21/'model.pt',map_location='cuda',weights_only=True)
    assert ck['source']==digest(Path(__file__)) and ck['cutoff']==CUTOFF
    nets=[]
    for state in ck['states']:
        m=network(96)
        m.load_state_dict(state)
        nets.append(m.eval())
    def net(a):return sum(m(a).flatten() for m in nets)/len(nets)
    c,local=ck['coef'],ck['local']
    x=[fn(day) for fn in (kernel,resize,hazard)]
    g=np.repeat(group(w[w>2]),w[w>2])
    assert all(a.shape==(len(g),32) for a in x)
    out=np.empty((len(g),6),'f')
    for start in range(0,len(g),200000):
        sl=slice(start,start+200000)
        a=(torch.cat([tensor(t[sl]) for t in x],1).float()/ck['scale']).clamp(-6,6)
        conf=a.clone().reshape(-1,3,4,8)
        conf[:,:2,:,:5]=0
        conf[:,2,:,:4]=0
        b=conf.flatten(1)
        index=tensor(g[sl])
        d=net(a)
        def linear(v):return (v@(local[:,1:]/local[:,:1]).T).gather(1,index[:,None]).flatten()
        scores=torch.stack([a@c[1:]/c[0],(a-b)@c[1:]/c[0],linear(a),linear(a-b),
                        (d-net(a[:1]*0))/local[index,0],(d-net(b))/local[index,0]],1)
        out[sl]=scores.clamp(-.5,.5).cpu().numpy()
    assert np.isfinite(out).all()
    return out

def cold14():
    rows,q,pos=selection(14)
    a=load('train','cand')
    mask=np.repeat(load('train','ctx')[:,2]<CUTOFF,np.diff(load('train','ptr')))
    seen=np.bincount(a[mask],minlength=int(a.max())+1)>0
    return rows,2*np.add.reduceat(seen[a[pos]],q[:-1],dtype=np.int32)<np.diff(q)

def evaluate():
    from scripts.benchmark_v17 import baseline,measure,unrefreshed
    from scripts.select_kernel_v18 import select
    res={}
    for day in [14,15]:
        ctx,p,y,w,cold,z,d,update=baseline(day)
        if day==14:
            rows,cold=cold14()
            np.testing.assert_array_equal(ctx,load('train','ctx')[rows])
        print('Evaluation',day,len(w),'majority new',cold.sum(),'wide and new',sum(cold&(w>40)),flush=True)
        raw=np.zeros((len(y),6),'f')
        raw[np.repeat(w>2,w)]=predict(day,w)
        np.save(V21/f'pred_{day}.npy',raw)
        preds=[raw[:,j]*a for j in range(6) for a in ALPHAS]
        res[str(day)]=measure(str(day),ctx,p,y,w,cold,z,preds)
        if day==14:
            val=ctx[:,2]%86400>=17*3600
            mask=np.repeat(val,w)
            late=np.load(V16/'late.npy')+update[mask]
            res['late']=measure('late',ctx[val],np.r_[0,w[val].cumsum()],y[mask],w[val],cold[val],late,[x[mask] for x in preds])
        else:
            res['original']=measure('original',ctx,p,y,w,cold,unrefreshed(w,cold)+d,preds)
    (V21/'grid.json').write_text(json.dumps(res,indent=2))
    i=select(res)
    if i is not None:
        keys=[V21/'model.pt',V21/'grid.json',V16.parent/'v16_selected/selection.json',Path(__file__)]
        cfg=dict(index=i,component=i//len(ALPHAS),alpha=ALPHAS[i%len(ALPHAS)],dev=res['15'][i]['scores'],
                 sha={str(k):digest(k) for k in keys})
        print('Selected',cfg)
        (V21/'choice.json').write_text(json.dumps(cfg,indent=2))
if __name__=='__main__':
    if '--evaluate' not in sys.argv:train()
    evaluate()
