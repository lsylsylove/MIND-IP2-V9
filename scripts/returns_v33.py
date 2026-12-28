"""Prepare delayed and two-return evidence with strictly past displays."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.trace_v33 import previous,load,ROOT,indices,V33,STORE,digest
from scripts.hazard_v20 import WARM,V14
from scripts.transition_features import corpus,observations,pairs,DATA

def link(ctx,p,second):
    w=np.diff(p)
    t=ctx[:,2]
    prev=previous(ctx)
    dst=np.flatnonzero(prev>=0)
    mid=prev[dst]
    src=prev[mid] if second else mid
    dur=t[dst]-t[src]
    ok=(src>=0)&(t[src]>=12*86400)&(dur<=21600)&(w[src]>2)&(w[dst]>=2)
    if second:
        ok&=(t[mid]-t[src]<=5400)&(t[mid]>t[src])&(t[dst]>t[mid])
    else:ok&=(dur>5400)
    dst,src=dst[ok],src[ok]
    assert np.all(t[dst]>t[src]) and np.array_equal(ctx[src,1],ctx[dst,1])
    pred=np.full(len(t),-1,'i')
    pred[dst]=src
    size=np.zeros(len(t),'i8')
    size[dst]=w[src]
    return pred,np.r_[0,size.cumsum()],dst,src,mid[ok]

def transform(obs):
    a=obs.copy()
    for j in [0,1,2,4,5,6,9,13,14,15]:a[:,j]=np.log1p(a[:,j])
    return a

def store(day,kind,src,dst,p,c,ctx,z,ix,after,first):
    w=np.diff(p)[src]
    q=np.r_[0,w.cumsum()]
    s=z[ix].astype('f')
    peak=np.maximum.reduceat(s,q[:-1])
    center=s-np.repeat(np.add.reduceat(s,q[:-1])/w,w)
    margin=s-np.repeat(peak,w)
    prob=np.exp(margin)
    prob/=np.repeat(np.add.reduceat(prob,q[:-1]),w)
    x=np.zeros((len(ix),44),'f')
    x[:,0]=center
    x[:,1]=margin
    x[:,2]=prob
    x[:,3]=np.log(prob.clip(1.e-10))
    x[:,4]=np.repeat(np.log1p(w),w)
    x[:,5]=np.repeat(np.log1p(ctx[src,3]),w)
    x[:,6]=np.repeat(np.sqrt(np.add.reduceat(center*center,q[:-1])/w),w)
    x[:,7]=np.repeat(np.add.reduceat(prob*prob,q[:-1]),w)
    x[:,8]=kind
    x[:,9]=np.repeat((ctx[src,2]%86400)/86400,w)
    if kind:
        x[:,10:26]=transform(first)
        x[:,26]=np.repeat(np.add.reduceat(prob*first[:,3],q[:-1]),w)
    x[:,27:43]=transform(after)
    x[:,43]=np.repeat(np.add.reduceat(prob*after[:,3],q[:-1]),w)
    assert np.isfinite(x).all() and np.all(ctx[dst,2]//86400==day)
    path=STORE/f'visits_{kind}_{day}.npz'
    result=dict(x=x.astype('f2'),src=src,dst=dst,ix=ix,ptr=q,ids=c[ix],time=ctx[dst,2])
    if path.exists():
        with np.load(path) as prev:
            for k,v in result.items():np.testing.assert_array_equal(prev[k],v)
        print('Prefix checked',kind,day,len(dst),len(ix),flush=True)
    else:
        np.savez(path,**result)
        path.with_suffix('.json').write_text(json.dumps(dict(sha=digest(path),code=digest(Path(__file__)),
                                             cpp=digest(Path('src/transition.cpp')),trace=digest(Path('scripts/trace_v33.py'))),indent=2))
        print('Saved',kind,day,len(dst),len(ix),flush=True)

def frame(kind,day):
    path=STORE/f'visits_{kind}_{day}.npz'
    info=json.loads(path.with_suffix('.json').read_text())
    assert info['sha']==digest(path) and info['code']==digest(Path(__file__)) and info['cpp']==digest(Path('src/transition.cpp')) and info['trace']==digest(Path('scripts/trace_v33.py'))
    return dict(np.load(path))

def run(hidden):
    splits=['train','test']+(['official_test'] if hidden else [])
    ctx,p,c=corpus(splits)
    files=[ROOT/'early.npy',WARM/'dev.npy']
    spec=json.loads((ROOT/'early.json').read_text())
    assert spec['last_day']==11 and not spec['ip2'] and digest(files[0])==spec['sha256'] and digest(WARM/'best.pth')==spec['checkpoint_sha256']
    if hidden:
        files.append(V14/'early_official_test.npy')
        test=json.loads(files[-1].with_suffix('.json').read_text())
        assert test['sha256']==digest(files[-1]) and test['checkpoint_sha256']==spec['checkpoint_sha256']
    z=np.concatenate([np.load(f) for f in files])
    assert len(z)==len(c)
    before,offset=pairs(ctx,p)
    np.testing.assert_array_equal(before,np.load(DATA/'transitions/previous.npy',mmap_mode='r')[:len(ctx)])
    old=np.load(DATA/'transitions/observations.npy',mmap_mode='r')
    for kind in [0,1]:
        pred,off,dst,src,mid=link(ctx,p,kind)
        if kind:np.testing.assert_array_equal(before[mid],src)
        print('Constructing',kind,len(dst),int(off[-1]),flush=True)
        if hidden:
            unused=ctx[dst,2]//86400<15
            pred[dst[unused]]=-1
            off=np.r_[0,np.where(pred>=0,np.diff(p)[pred],0).cumsum()]
        a=observations(ctx,p,c,pred,off)
        for day in (range(15,23) if hidden else range(12,16)):
            mask=(ctx[dst,2]//86400==day)
            u,v=src[mask],dst[mask]
            ix=indices(p,u)
            after=a[indices(off,v)]
            first=old[indices(offset,mid[mask])] if kind else None
            store(day,kind,u,v,p,c,ctx,z,ix,after,first)
        del a
if __name__=='__main__':run('--hidden' in sys.argv)
