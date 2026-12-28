"""Build causal user-level session signals from public lists and day-11 priors."""
import sys,ctypes,subprocess,tempfile,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.retention_v13 import ROOT,DATA,load,inputs,digest
from scripts.residual_tree import OUT
V14=ROOT.parent/'v14'
WARM=ROOT.parent/'temporal_fusion_v5'

def previous(ctx):
    uid,t=ctx[:,1],ctx[:,2]
    order=np.lexsort((t,uid))
    a,b=order[:-1],order[1:]
    ties=(uid[a]==uid[b])&(t[a]==t[b])
    valid=np.ones(len(ctx),bool)
    valid[a[ties]]=False
    valid[b[ties]]=False
    ok=valid[a]&valid[b]&(uid[a]==uid[b])&(t[b]>t[a])&(t[b]-t[a]<=86400)
    prior=np.full(len(t),-1,np.int32)
    prior[b[ok]]=a[ok]
    return prior

def session(ctx,p,c,prior,prev,off,prob,z,v,meta,rows):
    r=np.flatnonzero(prev>=0)
    if (len(p)!=len(ctx)+1 or p[0]!=0 or len(c)!=p[-1] or (np.diff(p)<=0).any()
        or len(prev)!=len(ctx) or len(prior)!=len(ctx) or len(off)!=len(p) or off[0] or off[-1]!=len(prob)
        or np.any(prev[r]>=len(ctx)) or np.diff(off)[prev<0].any()
        or not np.array_equal(np.diff(off)[r],np.diff(p)[prev[r]])
        or not np.array_equal(prior,previous(ctx)) or not np.array_equal(prior[r],prev[r])
        or z.shape!=c.shape or not np.isfinite(z).all() or not ((prob>=0)&(prob<=1)).all()
        or not len(rows) or rows[0]<0 or rows[-1]>=len(ctx) or (np.diff(rows)<=0).any()
        or meta.shape!=(len(v),2) or v.shape[1]!=128 or c.min()<0 or c.max()>=len(v) or not np.isfinite(v).all()):
        raise ValueError('Misaligned session data')
    ptr=np.r_[0,np.diff(p)[rows].cumsum()]
    result=np.zeros((ptr[-1],48),np.float32)
    args=[np.ascontiguousarray(a,dtype=d) for a,d in zip([ctx[:,2],p,c,prior,prev,off,prob,z,v,meta,rows,ptr],
          ['i','i8','i','i','i','i8','f','f','f','i','i','i8'])]+[result]
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'session.so'
        # Keep fast math local to this object. Linking with it enables
        # flush-to-zero in the Python process when the shared library loads.
        obj = str(lib) + '.o'
        subprocess.run(['g++','-std=c++17','-O3','-ffast-math','-fopenmp','-fPIC','-march=native','-c',
                        'src/session_v14.cpp','-o',obj],check=True)
        subprocess.run(['g++','-shared','-fopenmp',obj,'-o',str(lib)],check=True)
        f=ctypes.CDLL(str(lib)).session
        f.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*len(args)
        f.restype=None
        f(len(rows),len(v),*(a.ctypes.data for a in args))
    if not np.isfinite(result).all():raise ValueError('Invalid session features')
    return result

def run(hidden=False):
    ctx,p,c,prev,off,obs=inputs(hidden)
    a=json.loads((ROOT/'early.json').read_text())
    assert not a['ip2'] and a['last_day']==11 and a['checkpoint_sha256']==digest(WARM/'best.pth')
    scores=[np.load(ROOT/'early.npy'),np.load(WARM/'dev.npy')]
    if hidden:
        info=json.loads((V14/'early_official_test.json').read_text())
        assert info['checkpoint_sha256']==a['checkpoint_sha256'] and info['sha256']==digest(V14/'early_official_test.npy')
        scores.append(np.load(V14/'early_official_test.npy'))
    z=np.concatenate(scores)
    prob=np.load(ROOT/'structural/pred.npy',mmap_mode='r')[:off[-1]]
    v=np.load(ROOT.parent/'v9/basis.npy')
    meta=np.load(OUT/'meta.npy')[:,:2]
    prior=previous(ctx)
    day=ctx[:,2]//86400
    for d in (range(15,23) if hidden else (12,14,15)):
        # Retain two-candidate rows for a separate diagnostic.
        rows=np.flatnonzero((day==d)&(np.diff(p)>=2))
        path=V14/f'session_{d}.npy'
        print('Building',d,len(rows),'active',int((prior[rows]>=0).sum()),flush=True)
        arr=session(ctx,p,c,prior,prev,off,prob,z,v,meta,rows).astype('f2')
        if path.exists():
            np.testing.assert_array_equal(arr,np.load(path,mmap_mode='r'))
            print('Verified',d,arr.shape,flush=True)
        else:
            np.save(path,arr)
            path.with_suffix('.json').write_text(json.dumps(dict(day=d,sha256=digest(path),
                cpp=digest(Path('src/session_v14.cpp')),code=digest(Path(__file__))),indent=2))
            print('Saved',d,arr.shape,flush=True)
        del arr
if __name__=='__main__':run('--hidden' in sys.argv)
