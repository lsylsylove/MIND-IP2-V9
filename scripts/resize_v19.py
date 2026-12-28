"""Read historical slate-width changes without labels or model scores."""
import sys,ctypes,subprocess,tempfile,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.session_v14 import previous,ROOT,load,digest
from scripts.transition_features import corpus
V19=ROOT.parent/'v19'
CACHE=Path('/opt/mind-ip2-storage/cache_v19')

def response(ctx,p,c,rows):
    if (len(ctx)+1!=len(p) or len(c)!=p[-1] or c.min()<0 or p[0] or (np.diff(p)<=0).any()
        or not len(rows) or rows.min()<0 or rows.max()>=len(ctx) or (np.diff(rows)<=0).any()):
        raise ValueError('Misaligned pages')
    t=ctx[:,2]
    q=np.r_[0,np.diff(p)[rows].cumsum()]
    dest=np.full(len(ctx),-1,np.int64)
    dest[rows]=q[:-1]
    out=np.zeros((q[-1],32),np.float32)
    args=[np.ascontiguousarray(a,dtype=d) for a,d in zip([t,p,c,t.argsort(kind='stable'),previous(ctx),dest],
          ['i','i8','i','i','i','i8'])]+[out]
    with tempfile.TemporaryDirectory() as tmp:
        so=Path(tmp)/'resize.so'
        subprocess.run(['g++','-O3','-std=c++17','-march=native','-fPIC','-shared','src/resize_v19.cpp','-o',str(so)],check=True)
        f=ctypes.CDLL(str(so)).resize_signals
        f.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*len(args)
        f.restype=None
        f(len(ctx),int(c.max())+1,*(a.ctypes.data for a in args))
    return out,q

def run(hidden=False):
    CACHE.mkdir(parents=True,exist_ok=True)
    ctx,p,c=corpus(['train','test']+(['official_test'] if hidden else []))
    day=ctx[:,2]//86400
    days=list(range(15,23)) if hidden else [12,14,15]
    rows=np.flatnonzero(np.isin(day,days)&(np.diff(p)>2))
    print('Estimating response',len(rows),flush=True)
    feat,q=response(ctx,p,c,rows)
    for d in days:
        ix=np.flatnonzero(day[rows]==d)
        path=CACHE/f'response_{d}.npy'
        arr=np.empty((np.diff(q)[ix].sum(),32),'f2')
        pos=0
        for start in range(0,len(ix),30000):
            idx=ix[start:start+30000]
            w=q[idx+1]-q[idx]
            loc=np.repeat(q[idx]-np.r_[0,w.cumsum()[:-1]],w)+np.arange(w.sum())
            arr[pos:pos+len(loc)]=feat[loc]
            pos+=len(loc)
        assert pos==len(arr) and np.isfinite(arr).all()
        if path.exists():
            np.testing.assert_array_equal(arr,np.load(path,mmap_mode='r'))
            print('Verified prefix',d,arr.shape)
        else:
            np.save(path,arr)
            path.with_suffix('.json').write_text(json.dumps(dict(day=d,sha256=digest(path),
                cpp=digest(Path('src/resize_v19.cpp')),code=digest(Path(__file__))),indent=2))
            print('Saved',d,arr.shape)
        del arr
if __name__=='__main__':run('--hidden' in sys.argv)
