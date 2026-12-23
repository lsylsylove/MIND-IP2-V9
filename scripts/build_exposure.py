"""Compute past exposure statistics from impression ids, times and candidate sets only."""
import ctypes
from pathlib import Path
import subprocess
import tempfile
import argparse
import numpy as np
if __package__:
    from .cache_mind import OUT
else:
    from cache_mind import OUT


def compute(ctx, ptr, cand, kind="exposure"):
    if ptr[0] or ptr[-1]!=len(cand) or (np.diff(ptr)<=0).any() or len(ptr)!=len(ctx)+1:
        raise ValueError('Invalid impression offsets')
    if min(cand.min(),ctx[:,1].min(),ctx[:,2].min())<0 or len(ctx)>=2**31:
        raise ValueError('Invalid ID, timestamp or row count')
    times = np.ascontiguousarray(ctx[:,2],np.int32)
    users = np.ascontiguousarray(ctx[:,1],np.int32)
    ptr = np.ascontiguousarray(ptr,np.int64)
    cand = np.ascontiguousarray(cand,np.int32)
    order = times.argsort(kind='stable').astype(np.int32)
    by_user = np.lexsort((times,users)).astype(np.int32)
    dimensions={'exposure':16, 'audience':24, 'depth':32, 'coexposure':16, 'neighbors':16, 'containment':16, 'visibility':16, 'revisit':16, 'omission':16}
    if kind not in dimensions:
        raise ValueError(kind)
    if kind == 'audience':
        users = np.ascontiguousarray(ctx[:,3],np.int32)
    x = np.empty((len(cand),dimensions[kind]),np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp)/'exposure.so'
        src = Path(__file__).resolve().parents[1]/'src'/f'{kind}.cpp'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-fopenmp','-shared',str(src),'-o',str(lib)],check=True)
        func = getattr(ctypes.CDLL(str(lib)),kind)
        func.argtypes = [ctypes.c_int]*2 + [ctypes.c_void_p]*7
        func.restype = None
        func(len(ctx),int(cand.max())+1,*(a.ctypes.data for a in (times,users,ptr,cand,order,by_user,x)))
    return x


def build(root,kind,out=None):
    out=out or root
    splits = ['train','test','official_test']
    read = lambda key: [np.load(root/s/(key+'.npy'),mmap_mode='r') for s in splits]
    widths = np.concatenate([np.diff(p) for p in read('ptr')])
    slices = read('cand')
    sizes = np.cumsum([0]+list(map(len,slices)))
    print('Building',sizes[-1],'exposure vectors',flush=True)
    features = compute(np.concatenate(read('ctx')), np.r_[0,widths.cumsum()],np.concatenate(slices),kind)
    for s,start,end in zip(splits,sizes,sizes[1:]):
        values = features[start:end].astype(np.float16)
        if not np.isfinite(values).all():
            raise ValueError('Invalid exposure stats')
        (out/s).mkdir(parents=True,exist_ok=True)
        tmp=out/s/f'{kind}.partial.npy'
        np.save(tmp,values)
        dest=out/s/f'{kind}.npy'
        tmp.replace(dest)
        if root.resolve()!=out.resolve():
            (root/s/f'{kind}.npy').symlink_to(dest.resolve())
        print(s,values.shape,flush=True)
        del values


def build_depth_split(root,split):
    """Depth uses at most 30k past rows. Carry complete timestamp ties at the boundary."""
    previous = {'test':'train', 'official_test':'test'}[split]
    def load(name,key):
        return np.load(root/name/(key+'.npy'),mmap_mode='r')
    old,ctx = load(previous,'ctx'),load(split,'ctx')
    if len(old)<30000 or old[:,2].max()>=ctx[:,2].min():
        raise ValueError('Need a full chronological prefix')
    start=np.partition(old[:,2],-30000)[-30000]
    ix=np.flatnonzero(old[:,2]>=start)
    old_ptr=load(previous,'ptr')
    lengths=old_ptr[ix+1]-old_ptr[ix]
    old_ids=load(previous,'cand')
    prefix=np.concatenate([old_ids[old_ptr[i]:old_ptr[i+1]] for i in ix])
    ids=np.concatenate([prefix,load(split,'cand')])
    ptr=np.r_[0,lengths.cumsum(),len(prefix)+load(split,'ptr')[1:]]
    result=compute(np.concatenate([old[ix],ctx]),ptr,ids,'depth')[len(prefix):]
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite depth values')
    tmp=root/split/'depth.partial.npy'
    np.save(tmp,result.astype(np.float16))
    tmp.replace(root/split/'depth.npy')
    print(split,result.shape,flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=OUT)
    p.add_argument('--kind',choices=['audience','exposure','depth','coexposure','neighbors','containment','visibility','revisit','omission'],default='exposure')
    p.add_argument('--out',type=Path)
    p.add_argument('--depth-split',choices=['test','official_test'])
    args=p.parse_args()
    if args.depth_split:
        if args.kind!='depth':
            p.error('--depth-split requires --kind depth')
        build_depth_split(args.cache,args.depth_split)
    else:
        build(args.cache,args.kind,args.out)
