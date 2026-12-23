"""Construct retrospective observations only after the reader's second page."""
import ctypes,sys,argparse,tempfile,subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.residual_tree import load
DATA=Path('/opt/mind-ip2-storage/cache_v6')


def pairs(ctx,ptr):
    uid,t=ctx[:,1],ctx[:,2]
    order=np.lexsort((t,uid))
    a,b=order[:-1],order[1:]
    ties=(uid[a]==uid[b])&(t[a]==t[b])
    unique=np.ones(len(ctx),bool)
    unique[a[ties]]=False
    unique[b[ties]]=False
    valid=unique[a]&unique[b]&(uid[a]==uid[b])&(t[b]>t[a])&(t[b]-t[a]<=5400)
    prev=np.full(len(ctx),-1,np.int32)
    prev[b[valid]]=a[valid]
    size=np.zeros(len(ctx),np.int64)
    size[b[valid]]=ptr[a[valid]+1]-ptr[a[valid]]
    return prev,np.r_[0,size.cumsum()]


def observations(ctx,ptr,ids,prev,off):
    if ptr[-1]!=len(ids) or len(ptr)!=len(ctx)+1 or min(np.diff(ptr))<=0:
        raise ValueError('Invalid offsets')
    t=np.ascontiguousarray(ctx[:,2],np.int32)
    uid=np.ascontiguousarray(ctx[:,1],np.int32)
    order=t.argsort(kind='stable').astype(np.int32)
    out=np.empty((off[-1],16),np.float32)
    args=[t,uid,np.ascontiguousarray(ptr,np.int64),np.ascontiguousarray(ids,np.int32),
          order,np.ascontiguousarray(prev,np.int32),np.ascontiguousarray(off,np.int64),out]
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(__file__).resolve().parents[1]/'src/transition.cpp'
        lib=Path(tmp)/'transition.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared','-fopenmp',str(src),'-o',str(lib)],check=True)
        fn=ctypes.CDLL(str(lib)).transitions
        fn.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*len(args)
        fn.restype=None
        fn(len(ctx),int(ids.max())+1,*(x.ctypes.data for x in args))
    if not np.isfinite(out).all():
        raise ValueError('Invalid structural features')
    return out


def corpus(splits):
    ctx=np.concatenate([load(s,'ctx') for s in splits])
    ptr=np.r_[0,np.concatenate([np.diff(load(s,'ptr')) for s in splits]).cumsum()]
    ids=np.concatenate([load(s,'cand') for s in splits])
    return ctx,ptr,ids


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    ctx,p,c=corpus(['train','test','official_test'])
    prev,off=pairs(ctx,p)
    print('Matched visits',np.sum(prev>=0),'items',off[-1],flush=True)
    data=observations(ctx,p,c,prev,off)
    print('Completed transitions',data.shape,flush=True)
    for k,x in [('previous',prev),('offsets',off),('observations',data)]:
        np.save(out/f'{k}.npy',x)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DATA/'transitions')
    main(**vars(p.parse_args()))
