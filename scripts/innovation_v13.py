"""Aggregate differences in conditional click estimates from earlier completed visits."""
import ctypes,json,sys,tempfile,subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.posterior_v13 import frame,ROOT,V13,digest


def aggregate(ctx,p,c,prev,off,prob,neural,post,rows):
    t=np.ascontiguousarray(ctx[:,2],np.int32)
    r=np.flatnonzero(prev>=0)
    if (len(p)!=len(t)+1 or p[0] or np.any(np.diff(p)<=0) or p[-1]!=len(c) or np.any(c<0) or
        len(prev)!=len(ctx) or np.any(prev[r]>=len(ctx)) or len(off)!=len(p) or off[0] or
        not np.array_equal(np.diff(off)[r],np.diff(p)[prev[r]]) or np.diff(off)[prev<0].any() or
        off[-1]!=len(prob) or len(neural)!=len(c) or post.shape!=(len(prob),3) or
        np.any(t[r]<=t[prev[r]]) or np.any(ctx[r,1]!=ctx[prev[r],1]) or
        not len(rows) or rows[0]<0 or rows[-1]>=len(t) or np.any(np.diff(rows)<=0) or
        not np.isfinite(neural).all() or not ((prob>=0)&(prob<=1)).all() or
        not ((post>=0)&(post<=1)).all()):
        raise ValueError('Invalid earlier observations')
    pos=np.full(len(ctx),-1,np.int64)
    w=np.diff(p)[rows]
    pos[rows]=np.r_[0,w.cumsum()[:-1]]
    out=np.zeros((w.sum(),32),np.float32)
    args=[t,np.ascontiguousarray(p,np.int64),np.ascontiguousarray(c,np.int32),
        t.argsort(kind='stable').astype(np.int32),np.ascontiguousarray(prev,np.int32),
        np.ascontiguousarray(off,np.int64),np.ascontiguousarray(prob,np.float32),
        np.ascontiguousarray(neural,np.float32),np.ascontiguousarray(post,np.float32),pos,out]
    with tempfile.TemporaryDirectory() as d:
        lib=Path(d)/'innovation.so'
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared','-march=native',
                        'src/innovation_v13.cpp','-o',str(lib)],check=True)
        f=ctypes.CDLL(str(lib)).innovation
        f.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*len(args)
        f.restype=None
        f(len(ctx),int(c.max())+1,*(a.ctypes.data for a in args))
    return out

def run(hidden=False):
    ctx,p,c,prev,off,_,_,neural=frame(hidden)
    post=np.load(V13/('posterior_all.npy' if hidden else 'posterior.npy'),mmap_mode='r')
    prob=np.load(ROOT/'structural/pred.npy',mmap_mode='r')[:off[-1]]
    day=ctx[:,2]//86400
    keep=(prev>=0)&(day[prev]>=14)
    assert (post[np.repeat(keep,np.diff(off)),0]>0).all()
    rows=np.flatnonzero((np.diff(p)>2)&(day>=(15 if hidden else 14)))
    z=aggregate(ctx,p,c,prev,off,prob,neural,post,rows)
    print('Aggregated',len(rows),z.shape,flush=True)
    ptr=np.r_[0,np.diff(p)[rows].cumsum()]
    for d in np.unique(day[rows]):
        ix=np.flatnonzero(day[rows]==d)
        w=np.diff(ptr)[ix]
        loc=np.r_[0,w.cumsum()]
        path=V13/f'updates_{d}.npy'
        exists=path.exists()
        tmp=path.with_suffix('.partial.npy')
        dest=np.load(path,mmap_mode='r') if exists else np.lib.format.open_memmap(tmp,mode='w+',dtype='f2',shape=(int(loc[-1]),32))
        assert dest.shape==(loc[-1],32)
        for i in range(0,len(ix),12000):
            r=ix[i:i+12000]
            sl=slice(loc[i],loc[i+len(r)])
            at=np.repeat(ptr[r]-loc[i:i+len(r)],w[i:i+len(r)])+np.arange(sl.start,sl.stop)
            q=z[at].astype('f2')
            if not np.isfinite(q).all():raise ValueError('Invalid feature')
            if exists:np.testing.assert_array_equal(dest[sl],q)
            else:dest[sl]=q
        if not exists:
            dest.flush()
            tmp.replace(path)
        print('Verified' if exists else 'Saved',d,dest.shape,flush=True)
if __name__=='__main__':run('--hidden' in sys.argv)
