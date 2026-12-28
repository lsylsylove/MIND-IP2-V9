"""Chronological matched return statistics, excluding the current article from overlap."""
import ctypes, sys, subprocess, tempfile, json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.reader_response_v9 import corpus, DATA, ROOT, digest, load, priors
V13=ROOT.parent/'v13'

def matched(ctx,p,c,prev,off,seen):
    rows=np.flatnonzero(prev>=0)
    if (len(p)!=len(ctx)+1 or p[0]!=0 or len(prev)!=len(ctx) or len(off)!=len(p) or
        off[0]!=0 or off[-1]!=len(seen) or p[-1]!=len(c) or (np.diff(p)<=0).any() or
        np.any(c<0) or (prev[rows]>=len(ctx)).any() or np.diff(off)[prev<0].any() or
        not np.array_equal(np.diff(p)[prev[rows]],np.diff(off)[rows]) or
        np.any(ctx[prev[rows],1]!=ctx[rows,1]) or np.any(ctx[prev[rows],2]>=ctx[rows,2]) or
        not ((seen==0)|(seen==1)).all()):
        raise ValueError('Inconsistent return data')
    out=np.zeros((len(seen),20),dtype=np.float32)
    t=np.ascontiguousarray(ctx[:,2],np.int32)
    args=[t,np.ascontiguousarray(ctx[:,1],np.int32),np.ascontiguousarray(p,np.int64),
          np.ascontiguousarray(c,np.int32),t.argsort(kind='stable').astype('i'),
          np.ascontiguousarray(prev,np.int32),np.ascontiguousarray(off,np.int64),
          np.ascontiguousarray(seen,np.float32),out]
    with tempfile.TemporaryDirectory() as d:
        so=Path(d)/'retention.so'
        subprocess.run(['g++','-O3','-march=native','-std=c++17','-fPIC','-shared','-fopenmp',
                        'src/retention_v13.cpp','-o',str(so)],check=True)
        f=ctypes.CDLL(str(so)).retention
        f.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*len(args)
        f.restype=None
        f(len(ctx),int(c.max())+1,*(x.ctypes.data for x in args))
    if not np.isfinite(out).all():raise ValueError('Invalid evidence')
    return out

def inputs(hidden):
    splits=['train','test']+(['official_test'] if hidden else [])
    ctx,p,c=corpus(splits)
    base=DATA/'transitions'
    prev=np.load(base/'previous.npy')[:len(ctx)]
    off=np.load(base/'offsets.npy')[:len(ctx)+1]
    obs=np.load(base/'observations.npy',mmap_mode='r')[:off[-1]]
    return ctx,p,c,prev,off,obs

def run(hidden):
    ctx,p,c,prev,off,obs=inputs(hidden)
    path=V13/('matches_all.npy' if hidden else 'matches.npy')
    if path.exists():raise FileExistsError(path)
    print('Matching',len(ctx),len(obs),flush=True)
    out=matched(ctx,p,c,prev,off,obs[:,3]).astype('f2')
    if hidden:
        old=np.load(V13/'matches.npy',mmap_mode='r')
        np.testing.assert_array_equal(old,out[:len(old)])
    np.save(path,out)
    path.with_suffix('.json').write_text(json.dumps(dict(shape=list(out.shape),sha256=digest(path),
        cpp=digest(Path('src/retention_v13.cpp')),script=digest(Path(__file__))),indent=2))
    print('Saved',path,out.shape,flush=True)

if __name__=='__main__':run('--hidden' in sys.argv)
