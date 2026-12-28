"""Check whether labeled training clicks update the supplied static history."""
import ctypes, subprocess, sys, tempfile, json
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.profiles_v9 import OUT, V9, load
from scripts.evaluate_v9 import Benchmark
from scripts.select_v9 import adjust


def project():
    # Fit the basis only on the early training period.
    series=load('train','ctx')[:,2]//86400<=11
    ids=load('train','cand')[np.repeat(series,np.diff(load('train','ptr')))]
    freq=np.bincount(ids,minlength=len(np.load(OUT/'meta.npy')))
    f=torch.tensor(freq/freq.sum(),dtype=torch.float32)
    parts=[]
    for name in ('semantic','bge'):
        m=torch.tensor(np.load(OUT/f'{name}.npy'),dtype=torch.float32)
        parts.append(normalize(m-f@m,dim=-1))
    x=torch.cat(parts,dim=1)
    d,u=torch.linalg.eigh(x.T@(f[:,None]*x))
    v=normalize(x@(u[:,-128:]*(d[-128:]+.0001).pow(-.15)),dim=-1)
    return v.contiguous().numpy()


def examples(until,nusers):
    ctx,p,c,y=[load('train',k) for k in ('ctx','ptr','cand','labels')]
    w=np.diff(p)
    keep=ctx[:,2]//86400<=until
    clicks=np.add.reduceat(y,p[:-1])
    if (clicks<=0).any() or (clicks>=w).any():raise ValueError('Invalid groups')
    order=np.argsort(ctx[:,1],kind='stable')
    order=order[keep[order]]
    widths=w[order]
    ptr=np.r_[0,np.cumsum(widths)]
    indices=np.repeat(p[order]-ptr[:-1],widths)+np.arange(ptr[-1])
    negative=np.repeat(-clicks[order]/(widths-clicks[order]),widths)
    coeff=np.where(y[indices],1.,negative).astype('f')
    users=ctx[order,1]
    return ptr[np.searchsorted(users,np.arange(nusers+1))],c[indices],coeff


def features(split,rows,until,basis):
    ctx,p,c=[load(split,k) for k in ('ctx','ptr','cand')]
    if not np.all(ctx[rows,2]//86400>until):raise ValueError('Overlapping training and prediction days')
    ptr=np.r_[0,np.diff(p)[rows].cumsum()]
    cand=c[np.repeat(p[rows]-ptr[:-1],np.diff(ptr))+np.arange(ptr[-1])]
    user=np.ascontiguousarray(ctx[rows,1],np.int32)
    past,shown,coeff=examples(until,int(user.max())+1)
    meta=np.ascontiguousarray(np.load(OUT/'meta.npy')[:,:2],np.int32)
    if (basis.shape!=(len(meta),128) or min(cand.min(),shown.min(),user.min())<0
        or max(cand.max(),shown.max())>=len(meta) or past[-1]>len(shown)
        or len(shown)!=len(coeff) or not np.isfinite(basis).all()):raise ValueError('Incorrect indices')
    out=np.zeros((len(cand),9),np.float32)
    args=[ptr,cand,user,past,shown,coeff,meta,np.ascontiguousarray(basis,np.float32),out]
    assert all(a.flags.c_contiguous for a in args) and [a.dtype.str for a in args]==['<i8','<i4','<i4','<i8','<i4','<f4','<i4','<f4','<f4']
    with tempfile.TemporaryDirectory() as td:
        so=Path(td)/'feedback.so'
        # Keep fast math local to this object. Linking with it enables
        # flush-to-zero in the Python process when the shared library loads.
        obj = str(so) + '.o'
        subprocess.run(['g++','-O3','-fopenmp','-ffast-math','-march=native','-c','-fPIC','src/past_clicks.cpp','-o',obj],check=True)
        subprocess.run(['g++','-shared','-fopenmp',obj,'-o',str(so)],check=True)
        fn=ctypes.CDLL(str(so)).past_clicks
        fn.restype=None
        fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*len(args)
        fn(len(rows),*(a.ctypes.data for a in args))
    if not np.isfinite(out).all():raise ValueError('Invalid outputs')
    return out.astype('f2')


def diagnostic(temporal):
    b=Benchmark(temporal)
    x=np.load(V9/f'response_{b.split}.npy',mmap_mode='r')[b.valid]
    z=adjust(b.base,b.multi,x,[0,0,.42]+[0]*15)
    dest=V9/f'known_{b.split}.npy'
    if not dest.exists():
        a=features(b.split,np.flatnonzero(b.rows),12 if temporal else 14,np.load(V9/'basis.npy'))
        np.save(dest,a)
    t=np.load(dest).T.copy()
    ref=b.measure(z)
    results=[]
    for j,col in enumerate(t):
        v=col.astype('f')
        v[~b.multi]=0
        for s in ([.04,.18,-.04] if j<7 else [-.2,-1.,-4.,.2]):
            r=b.measure(z+s*v)
            delta={k:r[k]-ref[k] for k in ['delta','cold','late','empty','wide']}
            results.append(dict(column=j,scale=s,**delta))
            print(b.split,j,s,*(round(z,7) for z in delta.values()),flush=True)
    (V9/f'known_{b.split}.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    if not (V9/'basis.npy').exists():np.save(V9/'basis.npy',project())
    for temporal in [True,False]:diagnostic(temporal)
