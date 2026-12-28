"""Aggregate the changes in inferred click probability after eligible revisits."""
from pathlib import Path
import sys,json,ctypes,tempfile,subprocess
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.posterior_v33 import score,restore,frame,load,digest,V33,STORE
from scripts.interest_v25 import query
CPP=Path('src/late_return_v33.cpp')

def events(day,kind,ck,users):
    v=frame(kind,day)
    raw=v['x']
    probs=score(ck,raw).clip(.00001,.99999)
    w=np.diff(v['ptr'])
    def norm(a):
        return a/np.repeat(np.add.reduceat(a,v['ptr'][:-1]),w)
    overlap=raw[:,34].astype('f')
    delay=np.exp(raw[:,27].astype('f'))-1
    before,after=probs.T
    values=np.stack((before,after,overlap**2,1800/(1800+delay),norm(after)-norm(before),
                     (after-before)*(raw[:,30]==0),(after-before)*(raw[:,4]>np.log(40.5)),
                     (after>.25).astype('f')-(before>.25).astype('f')),1).astype('f')
    assert np.all(v['time']//86400==day)
    return np.repeat(v['time'],w),np.repeat(users[v['src']],w),v['ids'],values

def emit(t,u,ids,values,ctx,p,c,result,part):
    if (len(t)!=len(u) or len(t)!=len(ids) or not len(t) or values.shape!=(len(t),8)
        or not np.isfinite(values).all() or ids.min()<0 or c.min()<0 or len(c)>2**31-1
        or p[0] or p[-1]!=len(c) or len(p)!=len(ctx)+1 or (np.diff(p)<=0).any()
        or result.shape!=(len(c),32) or not result.flags.c_contiguous or result.dtype!=np.float32 or part not in (0,1)):
        raise ValueError('Invalid return aggregation')
    args=[np.ascontiguousarray(a,dtype=d) for a,d in zip(
          (t.argsort(kind='stable'),t,u,ids,values,ctx[:,2].argsort(kind='stable'),ctx[:,2],ctx[:,1],p,c),
          ['i','i','i','i','f','i','i','i','i8','i'])]
    with tempfile.TemporaryDirectory() as tmp:
        so=Path(tmp)/'late.so'
        subprocess.run(['g++','-O3','-fopenmp','-std=c++17','-march=native','-fPIC','-shared',str(CPP),'-o',str(so)],check=True)
        fn=ctypes.CDLL(str(so)).late_return
        fn.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*10+[ctypes.c_int,ctypes.c_void_p]
        fn.restype=None
        fn(int(max(ids.max(),c.max()))+1,len(t),len(ctx),*(a.ctypes.data for a in args),part,result.ctypes.data)

def run(days):
    users=np.concatenate([load(s,'ctx')[:,1] for s in ['train','test','official_test']])
    ck=restore()
    prev={}
    for day in days:
        split,rows,w,pos=query(day)
        ctx=load(split,'ctx')[rows]
        q=np.r_[0,w.cumsum()]
        c=load(split,'cand')[pos]
        out=np.zeros((len(pos),32),'f')
        for kind in (0,1):
            now=events(day,kind,ck,users)
            if day>13:
                past=prev.get((day-1,kind))
                if past is None:past=events(day-1,kind,ck,users)
                joined=tuple(np.concatenate(ab) for ab in zip(past,now))
            else:joined=now
            prev.pop((day-1,kind),None)
            prev[day,kind]=now
            emit(*joined,ctx,q,c,out,kind)
            print(day,kind,len(joined[0]),float(np.mean(out[:,16*kind]>0)),flush=True)
            del joined
        assert np.isfinite(out).all()
        path=STORE/f'aggregate_{day}.npy'
        if path.exists():
            np.testing.assert_array_equal(out.astype('f2'),np.load(path,mmap_mode='r'))
        else:
            np.save(path,out.astype('f2'))
            path.with_suffix('.json').write_text(json.dumps(dict(sha=digest(path),code=digest(Path(__file__)),
                                        cpp=digest(CPP),model=digest(V33/'posterior.pt'))))
        del out

def read(day):
    path=STORE/f'aggregate_{day}.npy'
    cfg=json.loads(path.with_suffix('.json').read_text())
    assert cfg['sha']==digest(path) and cfg['code']==digest(Path(__file__)) and cfg['cpp']==digest(CPP) and cfg['model']==digest(V33/'posterior.pt')
    return np.load(path,mmap_mode='r')
if __name__=='__main__':run(list(map(int,sys.argv[1:])))
