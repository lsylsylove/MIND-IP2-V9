"""Early-reader revisit probabilities, including fully observed nonreturns."""
import sys,json,ctypes,tempfile,subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.session_v14 import ROOT,WARM,V14,digest,load
from scripts.transition_features import corpus
V20=ROOT.parent/'v20'
CACHE=Path('/opt/mind-ip2-storage/cache_v20')

def follow(ctx,p):
    uid,t=ctx[:,1],ctx[:,2]
    order=np.lexsort((t,uid))
    a,b=order[:-1],order[1:]
    ties=(uid[a]==uid[b])&(t[a]==t[b])
    valid=np.ones(len(t),bool)
    valid[a[ties]]=False
    valid[b[ties]]=False
    same=(uid[a]==uid[b])&(t[b]>t[a])
    nxt=np.full(len(t),-1,np.int32)
    # An ambiguous return still establishes that there was at least one visit.
    nxt[a[same]]=b[same]
    gap=np.full(len(t),1000000,np.int32)
    gap[b[same]]=t[b[same]]-t[a[same]]
    width=np.searchsorted([5,10,20,40,80],np.diff(p))
    history=np.searchsorted([0,5,20,50],ctx[:,3])
    recency=np.searchsorted([90,600,3600,86400],gap)
    risk=((width*5+history)*5+recency)*6+(t%86400)//14400
    risk[~valid]=-1
    assert risk.max()<1024
    return nxt,risk

def response(ctx,p,c,z,rows):
    if (len(ctx)+1!=len(p) or len(c)!=p[-1] or c.min()<0 or p[0] or (np.diff(p)<=0).any()
        or z.shape!=c.shape or not np.isfinite(z).all() or not len(rows) or rows.min()<0
        or rows.max()>=len(ctx) or (np.diff(rows)<=0).any()):
        raise ValueError('Misaligned hazard inputs')
    t=ctx[:,2]
    nxt,risk=follow(ctx,p)
    q=np.r_[0,np.diff(p)[rows].cumsum()]
    dest=np.full(len(ctx),-1,np.int64)
    dest[rows]=q[:-1]
    out=np.zeros((q[-1],32),np.float32)
    args=[np.ascontiguousarray(a,dtype=d) for a,d in zip([t,p,c,t.argsort(kind='stable'),nxt,risk,z,dest],
          ['i','i8','i','i','i','i','f','i8'])]+[out]
    with tempfile.TemporaryDirectory() as tmp:
        so=Path(tmp)/'hazard.so'
        subprocess.run(['g++','-O3','-std=c++17','-march=native','-fPIC','-shared','src/hazard_v20.cpp','-o',str(so)],check=True)
        f=ctypes.CDLL(str(so)).hazard
        f.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*len(args)
        f.restype=None
        f(len(ctx),int(c.max())+1,*(a.ctypes.data for a in args))
    return out,q

def run(hidden=False):
    CACHE.mkdir(parents=True,exist_ok=True)
    ctx,p,c=corpus(['train','test']+(['official_test'] if hidden else []))
    a=json.loads((ROOT/'early.json').read_text())
    assert not a['ip2'] and a['last_day']==11 and a['checkpoint_sha256']==digest(WARM/'best.pth')
    assert a['sha256']==digest(ROOT/'early.npy') and json.loads((ROOT/'structural/report.json').read_text())['last_day']==11
    files=[ROOT/'early.npy',WARM/'dev.npy']
    if hidden:
        info=json.loads((V14/'early_official_test.json').read_text())
        assert info['checkpoint_sha256']==a['checkpoint_sha256'] and info['sha256']==digest(V14/'early_official_test.npy')
        files.append(V14/'early_official_test.npy')
    z=np.concatenate([np.load(f) for f in files])
    day=ctx[:,2]//86400
    days=list(range(15,23)) if hidden else [12,14,15]
    rows=np.flatnonzero(np.isin(day,days)&(np.diff(p)>2))
    print('Estimating response',len(rows),flush=True)
    feat,q=response(ctx,p,c,z,rows)
    for d in days:
        ix=np.flatnonzero(day[rows]==d)
        path=CACHE/f'response_{d}.npy'
        # Raw impression order within files is not chronological.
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
                cpp=digest(Path('src/hazard_v20.cpp')),code=digest(Path(__file__))),indent=2))
            print('Saved',d,arr.shape)
        del arr
if __name__=='__main__':run('--hidden' in sys.argv)
