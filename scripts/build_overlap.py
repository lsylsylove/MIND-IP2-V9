"""Estimate item co-exposure with up to 50 distinct recent history entries per row."""
import argparse
import ctypes
from pathlib import Path
import subprocess
import tempfile
import numpy as np
if __package__:
    from .cache_mind import OUT
else:
    from cache_mind import OUT


def compute(ctx,ptr,cand,hist):
    if (ptr[0] or ptr[-1]!=len(cand) or len(ptr)!=len(ctx)+1 or (np.diff(ptr)<=0).any()
        or hist.ndim!=2 or len(hist)!=len(ctx) or not hist.shape[1]
        or cand.min()<1 or hist.min()<0 or ctx[:,2].min()<0):
        raise ValueError('Invalid history or offsets')
    times=np.ascontiguousarray(ctx[:,2],np.int32)
    order=times.argsort(kind='stable').astype(np.int32)
    result=np.empty((len(cand),16),np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(__file__).resolve().parents[1]/'src/overlap.cpp'
        lib=Path(tmp)/'overlap.so'
        subprocess.run(['g++','-std=c++17','-fopenmp','-O3','-march=native','-fPIC','-shared',str(src),'-o',str(lib)],check=True)
        func=ctypes.CDLL(str(lib)).overlap
        func.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*6
        func.restype=None
        args=[times,order,np.ascontiguousarray(ptr,np.int64),np.ascontiguousarray(cand,np.int32),
              np.ascontiguousarray(hist,np.int32),result]
        func(len(ctx),int(max(cand.max(),hist.max()))+1,hist.shape[1],*(x.ctypes.data for x in args))
    return result


def build(root,out):
    splits=['train','test','official_test']
    for s in splits:
        path=root/s/'overlap.npy'
        if path.exists() or path.is_symlink() or (out/s/'overlap.npy').exists():
            raise FileExistsError(path)
    def read(key):
        return [np.load(root/s/(key+'.npy'),mmap_mode='r') for s in splits]
    ptr=np.r_[0,np.concatenate([np.diff(p) for p in read('ptr')]).cumsum()]
    sizes=np.cumsum([0]+[len(c) for c in read('cand')])
    h=np.concatenate([x[:,-50:] for x in read('hist')])
    print('Building',len(h),'reader profiles for',ptr[-1],'candidates',flush=True)
    result=compute(np.concatenate(read('ctx')),ptr,np.concatenate(read('cand')),h)
    for s,start,end in zip(splits,sizes,sizes[1:]):
        (out/s).mkdir(parents=True,exist_ok=True)
        values=result[start:end].astype(np.float16)
        if not np.isfinite(values).all():
            raise ValueError('Invalid overlap')
        tmp=out/s/'overlap.partial.npy'
        np.save(tmp,values)
        dest=out/s/'overlap.npy'
        tmp.replace(dest)
        if root.resolve()!=out.resolve():
            (root/s/'overlap.npy').symlink_to(dest.resolve())
        print(s,values.shape,flush=True)
        del values


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=OUT)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    build(a.cache,a.out or a.cache)
