"""Calculate the change to a fixed model's article prior after completed returns."""
from pathlib import Path
import json,sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.retention_v34 import V34,STORE,cache,features,estimator,digest,indices,load,query,CUTOFF
from scripts.aggregate_v33 import emit,CPP
from scripts.review_v22 import get
from scripts.rank_v33 import V21,V9,V26,SLATE
STRUCT=V34.parent/'v6/structural/pred.npy'

def score(day,split,rows,w,pos):
    if day==13:
        ctx,p=load('train','ctx'),load('train','ptr')
        full=(ctx[:,2]//86400==13)&(np.diff(p)>2)
        keep=np.repeat(ctx[full,2]<CUTOFF,np.diff(p)[full])
        assert np.array_equal(rows,np.flatnonzero(full&(ctx[:,2]<CUTOFF)))
        z=np.load(V21/'offset.npy',mmap_mode='r')[keep]+np.load(V26/'refresh.npy')
        z+=np.clip(.3*np.load(V9/'response_train.npy',mmap_mode='r')[pos,2].astype('f'),-.5,.5)
        z+=np.clip(.24*np.load(SLATE/'slate_13.npy',mmap_mode='r')[keep,0].astype('f'),-.6,.6)
        return z
    if day==14:
        from scripts.compare_v28 import baseline
        ctx,_,_,ww,_,z,_=baseline(14)
        np.testing.assert_array_equal(ctx,load(split,'ctx')[rows])
        np.testing.assert_array_equal(ww,w)
        return z
    return get(31,split)[pos]

@torch.inference_mode()
def normalized(w,scores,target,device='cuda'):
    if np.any(target<=0) or np.any(target>=w) or w.sum()!=len(scores):raise ValueError('Invalid click mass')
    size=torch.as_tensor(w,device=device,dtype=torch.long)
    scores=torch.as_tensor(scores,device=device,dtype=torch.float32)
    index=torch.repeat_interleave(torch.arange(len(w),device=device),size,output_size=len(scores))
    count=torch.as_tensor(target,device=device,dtype=torch.float32)
    left=-torch.segment_reduce(scores,'max',lengths=size)-22
    right=-torch.segment_reduce(scores,'min',lengths=size)+22
    for _ in range(25):
        m=(left+right)*.5
        v=(scores+m[index]).sigmoid()
        low=torch.segment_reduce(v,'sum',lengths=size)<count
        left=torch.where(low,m,left)
        right=torch.where(low,right,m)
    assert (torch.segment_reduce(v,'sum',lengths=size)-count).abs().amax().item()<.001
    return v.cpu().numpy()

def likelihood(prob,kept):
    skip,click=prob.T
    return np.where(kept,np.log(click)-np.log(skip),np.log1p(-click)-np.log1p(-skip))

def events(day,est):
    split,rows,w,pos=query(day)
    ctx=load(split,'ctx')
    z=score(day,split,rows,w,pos)
    cand=load(split,'cand')[pos]
    start=sum(len(load(s,'ctx')) for s in (['train','test'] if day>15 else ['train'] if day==15 else []))
    q=np.r_[0,w.cumsum()]
    assert len(z)==q[-1]
    prev=cache('previous')[start:start+len(ctx)]-start
    off=cache('offsets')[start:start+len(ctx)+1]
    mapping=np.full(len(ctx),-1,dtype='i')
    mapping[rows]=np.arange(len(rows))
    dst=np.flatnonzero((prev>=0)&(mapping[prev.clip(min=0)]>=0)&(ctx[:,2]//86400==day)&
                       ((ctx[:,2]<CUTOFF) if day==13 else True))
    src=prev[dst]
    assert np.all(ctx[src,1]==ctx[dst,1]) and np.all(ctx[src,2]<ctx[dst,2])
    ix=indices(q,mapping[src])
    j=indices(off,dst)
    obs=cache('observations')[j]
    width=w[mapping[src]]
    np.testing.assert_array_equal(obs[:,1],np.repeat(width,width))
    np.testing.assert_array_equal(cand[ix],load(split,'cand')[indices(load(split,'ptr'),src)])
    p=np.r_[0,width.cumsum()]
    raw=np.load(STRUCT,mmap_mode='r')[j].clip(.00001,.99999)
    target=np.add.reduceat(raw,p[:-1]).clip(1,width-.01)
    kept=obs[:,3].astype(bool)
    prior=z[ix]
    before=normalized(width,prior,target)
    r=est(features(obs))
    llr=likelihood(r,kept).clip(-10.,10.)
    structural=np.log(raw)-np.log1p(-raw)
    pairs=[]
    for odds in [llr,structural]:
        after=normalized(width,prior+odds,target)
        diff=after-before
        alt=normalized(width,prior*.5+odds,target)-normalized(width,prior*.5,target)
        alt2=normalized(width,prior+odds*.55,target)-before
        x=np.stack([before,after,obs[:,7]**2,1800/(1800+obs[:,0]),alt,alt2,diff*(obs[:,1]>40),
                    diff/(.10+before)],1).astype('f')
        assert np.isfinite(x).all()
        pairs.append(x)
    print(day,'Returns',len(dst),'Candidates',len(ix),'Mean prior',before.mean(),'Mean changes',
          [np.abs(x[:,1]-x[:,0]).mean() for x in pairs],flush=True)
    return ctx[rows],q,cand,np.repeat(ctx[dst,2],width),np.repeat(ctx[src,1],width),cand[ix],pairs

def manifest(path):
    return {str(k):digest(k) for k in (path,CPP,V34/'posterior.pt',Path(__file__),STRUCT,
        Path('scripts/retention_v34.py'),Path('scripts/aggregate_v33.py'))}
def run(days):
    est=estimator()
    for day in days:
        ctx,q,cand,t,u,ids,pairs=events(day,est)
        out=np.zeros((len(cand),32),'f')
        for kind,x in enumerate(pairs):
            emit(t,u,ids,x,ctx,q,cand,out,kind)
        assert np.isfinite(out).all() and np.abs(out).max()<65000
        path=STORE/f'aggregate_{day}.npy'
        if path.exists():
            np.testing.assert_array_equal(out.astype('f2'),read(day))
        else:
            np.save(path,out.astype('f2'))
            path.with_suffix('.json').write_text(json.dumps(manifest(path)))
        print(day,'Saved, coverage',np.mean(out[:,0]>0),flush=True)
        del out
def read(day):
    path=STORE/f'aggregate_{day}.npy'
    assert json.loads(path.with_suffix('.json').read_text())==manifest(path)
    return np.load(path,mmap_mode='r')
if __name__=='__main__':run(list(map(int,sys.argv[1:])))
