"""Test within-reader updates from strictly earlier completed return visits."""
import ctypes,sys,tempfile,subprocess,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.build_v10 import CACHE,V10,V9,ROOT,DATA,load,corpus
from scripts.bench_v10 import Score,change,row_auc
from scripts.residual_tree import OUT

def rolling(ctx,p,c,previous,off,obs,prior,emb,meta,rows,firstday):
    valid=np.flatnonzero(previous>=0)
    if (len(ctx)!=len(previous) or len(p)!=len(ctx)+1 or off.shape!=p.shape or p[0] or off[0] or
        (np.diff(p)<=0).any() or p[-1]!=len(c) or off[-1]!=len(obs) or (np.diff(off)<0).any() or
        (np.diff(off)[previous<0]!=0).any() or (previous[valid]>=len(ctx)).any() or
        not np.array_equal(np.diff(off)[valid],np.diff(p)[previous[valid]]) or
        (ctx[previous[valid],1]!=ctx[valid,1]).any() or (ctx[previous[valid],2]>=ctx[valid,2]).any() or
        emb.shape!=(len(meta),128) or meta.shape[1]!=2 or c.min()<0 or c.max()>=len(meta) or
        len(c)!=len(prior) or not np.isfinite(emb).all() or not np.isfinite(obs).all() or not np.isfinite(prior).all()
        or ((obs<0)|(obs>1)).any() or not len(rows) or rows[0]<0 or rows[-1]>=len(ctx) or (np.diff(rows)<=0).any()):
        raise ValueError('Bad reader inputs')
    dest=np.full(len(ctx),-1,np.int64)
    ptr=np.r_[0,np.diff(p)[rows].cumsum()]
    dest[rows]=ptr[:-1]
    out=np.zeros((ptr[-1],12),np.float32)
    order=np.lexsort((ctx[:,2],ctx[:,1]))
    a=[np.ascontiguousarray(x,dtype) for x,dtype in zip([ctx[:,1],ctx[:,2],p,c,order,previous,off,obs,prior,emb,meta],
            ['i','i','i8','i','i','i','i8','f','f','f','i'])]+[dest,out]
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'rolling.so'
        # Keep fast math local to this object. Linking with it enables
        # flush-to-zero in the Python process when the shared library loads.
        obj = str(lib) + '.o'
        subprocess.run(['g++','-std=c++17','-O3','-ffast-math','-march=native','-fPIC','-c','src/rolling_interest.cpp','-o',obj],check=True)
        subprocess.run(['g++','-shared',obj,'-o',str(lib)],check=True)
        fn=ctypes.CDLL(str(lib)).rolling_interest
        fn.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*len(a)
        fn.restype=None
        fn(len(ctx),firstday,*(x.ctypes.data for x in a))
    if not np.isfinite(out).all():raise ValueError('Invalid reader scores')
    return out

def calculate(through):
    splits=['train']+(['test'] if through>=15 else [])+(['official_test'] if through>15 else [])
    ctx,p,c=corpus(splits)
    prev=np.load(DATA/'transitions/previous.npy')[:len(ctx)]
    off=np.load(DATA/'transitions/offsets.npy')[:len(ctx)+1]
    obs=np.load(ROOT/'structural/pred.npy',mmap_mode='r')[:off[-1]]
    prior=np.concatenate([np.load(ROOT/'early.npy')]+[np.load(V9/('recheck' if s=='test' else s)/'scores.npy') for s in splits[1:]])
    emb=np.load(ROOT.parent/'v9/basis.npy')
    meta=np.load(OUT/'meta.npy')[:,:2]
    rows=np.flatnonzero((ctx[:,2]//86400>=min(15,through))&(np.diff(p)>2))
    return rolling(ctx,p,c,prev,off,obs,prior,emb,meta,rows,13 if through==14 else 15)

def study(day):
    x=calculate(day)
    b=Score(day==14)
    assert len(x)==b.multi.sum()
    w=b.w[b.w>2]
    p=np.r_[0,w.cumsum()]
    active=np.maximum.reduceat(np.abs(x[:,0]),p[:-1])>0
    keep=np.repeat(active,w)
    x=x[keep]
    z=b.base[b.multi][keep]
    y=b.y[b.multi][keep]
    p=np.r_[0,w[active].cumsum()]
    ref=row_auc(p,y,z)
    uid=b.ctx[b.w>2,1][active]
    print(day,len(active),active.sum(),ref.mean(),flush=True)
    results=[]
    for j in range(12):
        for alpha in [.15,.5,1.,-.2]:
            d=row_auc(p,y,z+alpha*x[:,j])-ref
            m=change(uid,d)
            results.append(dict(column=j,alpha=alpha,overall=d.sum()/len(b.w),**m))
    for j in range(12):
        print(day,max((r for r in results if r['column']==j),key=lambda r:r['delta']),flush=True)
    (V10/f'rolling_{day}.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    study(15)
    study(14)
