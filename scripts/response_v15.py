"""Construct time-safe article response curves without reading click labels."""
import sys,ctypes,subprocess,tempfile,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.session_v14 import inputs,ROOT,load,V14,WARM,digest
V15=ROOT.parent/'v15'

def response(ctx,p,c,prev,off,prob,z,x,rows):
    r=np.flatnonzero(prev>=0)
    if (len(ctx)+1!=len(p) or len(c)!=p[-1] or c.min()<0 or len(prev)!=len(ctx)
        or len(off)!=len(p) or off[0] or off[-1]!=len(prob) or p[0] or (np.diff(p)<=0).any()
        or (prev[r]>=len(ctx)).any() or (np.diff(off)[prev<0]!=0).any()
        or not np.array_equal(np.diff(off)[r],np.diff(p)[prev[r]])
        or not (ctx[prev[r],2]<ctx[r,2]).all() or not (ctx[prev[r],1]==ctx[r,1]).all()
        or not np.isfinite(prob).all() or ((prob<0)|(prob>1)).any() or not np.isfinite(z).all()
        or z.shape!=c.shape or x.shape!=(len(c),5) or not np.isfinite(x).all()
        or not len(rows) or rows.min()<0 or rows.max()>=len(ctx) or (np.diff(rows)<=0).any()):
        raise ValueError('Inconsistent transition data')
    t=np.ascontiguousarray(ctx[:,2],np.int32)
    q=np.r_[0,np.diff(p)[rows].cumsum()]
    dest=np.full(len(ctx),-1,np.int64)
    dest[rows]=q[:-1]
    result=np.zeros((q[-1],48),np.float32)
    args=[np.ascontiguousarray(a,dtype=d) for a,d in zip([t,p,c,t.argsort(kind='stable'),prev,off,prob,z,x,dest],
          ['i','i8','i','i','i','i8','f','f','f','i8'])]+[result]
    with tempfile.TemporaryDirectory() as tmp:
        so=Path(tmp)/'response.so'
        subprocess.run(['g++','-O3','-std=c++17','-march=native','-fPIC','-shared','src/response_v15.cpp','-o',str(so)],check=True)
        f=ctypes.CDLL(str(so)).response
        f.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*len(args)
        f.restype=None
        f(len(ctx),int(c.max())+1,*(a.ctypes.data for a in args))
    return result,q

def run(hidden=False):
    V15.mkdir(exist_ok=True)
    ctx,p,c,prev,off,_=inputs(hidden)
    a=json.loads((ROOT/'early.json').read_text())
    assert not a['ip2'] and a['last_day']==11 and a['checkpoint_sha256']==digest(WARM/'best.pth')
    assert a['sha256']==digest(ROOT/'early.npy') and json.loads((ROOT/'structural/report.json').read_text())['last_day']==11
    files=[ROOT/'early.npy',WARM/'dev.npy']
    if hidden:
        info=json.loads((V14/'early_official_test.json').read_text())
        assert info['checkpoint_sha256']==a['checkpoint_sha256'] and info['sha256']==digest(V14/'early_official_test.npy')
        files.append(V14/'early_official_test.npy')
    z=np.concatenate([np.load(f) for f in files])
    prob=np.load(ROOT/'structural/pred.npy',mmap_mode='r')[:off[-1]]
    x=np.empty((len(c),5),'f')
    start=0
    for s in ['train','test']+(['official_test'] if hidden else []):
        print('Reading',s,flush=True)
        aff,expo=load(s,'affinity'),load(s,'exposure')
        stop=start+len(aff)
        x[start:stop,:4]=aff[:,:4]
        x[start:stop,4]=expo[:,14]
        start=stop
    assert start==len(c)
    day=ctx[:,2]//86400
    days=list(range(15,23)) if hidden else [12,14,15]
    rows=np.flatnonzero(np.isin(day,days)&(np.diff(p)>2))
    print('Estimating response',len(rows),flush=True)
    feat,q=response(ctx,p,c,prev,off,prob,z,x,rows)
    for d in days:
        ix=np.flatnonzero(day[rows]==d)
        path=V15/f'response_{d}.npy'
        # Raw impression order within files is not chronological.
        arr=np.empty((np.diff(q)[ix].sum(),48),'f2')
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
                cpp=digest(Path('src/response_v15.cpp')),code=digest(Path(__file__))),indent=2))
            print('Saved',d,arr.shape)
        del arr
if __name__=='__main__':run('--hidden' in sys.argv)
