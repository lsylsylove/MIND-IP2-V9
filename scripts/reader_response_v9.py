"""Estimate personalized item corrections from causally available feedback."""
import ctypes,json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.profiles_v9 import V9,ROOT,load,digest
from scripts.build_v8 import DATA,corpus
from scripts.predict_v8 import priors


def response(ctx,p,c,prev,off,prob,neural,profiles,rows):
    r=np.flatnonzero(prev>=0)
    if (len(p)!=len(ctx)+1 or p[0] or p[-1]!=len(c) or (np.diff(p)<=0).any() or (c<0).any()
        or len(prev)!=len(ctx) or (prev[r]>=len(ctx)).any() or len(off)!=len(p) or off[0] or off[-1]!=len(prob)
        or (np.diff(off)[prev<0]!=0).any() or not np.array_equal(np.diff(off)[r],np.diff(p)[prev[r]])
        or not (ctx[prev[r],2]<ctx[r,2]).all() or not (ctx[prev[r],1]==ctx[r,1]).all()
        or profiles.shape!=(len(ctx),160) or neural.shape!=(len(c),) or (np.diff(rows)<=0).any()
        or not len(rows) or rows[0]<0 or rows[-1]>=len(ctx)
        or not np.isfinite(neural).all() or not np.isfinite(prob).all() or ((prob<0)|(prob>1)).any()
        or not np.isfinite(profiles).all()):
        raise ValueError('Inconsistent past-reader inputs')
    time=np.ascontiguousarray(ctx[:,2],np.int32)
    width=np.diff(p)[rows]
    dest=np.full(len(ctx),-1,np.int64)
    dest[rows]=np.r_[0,width.cumsum()[:-1]]
    result=np.zeros((width.sum(),18),np.float32)
    arrays=[time,np.ascontiguousarray(p,np.int64),np.ascontiguousarray(c,np.int32),
            time.argsort(kind='stable').astype(np.int32),np.ascontiguousarray(prev,np.int32),
            np.ascontiguousarray(off,np.int64),np.ascontiguousarray(prob,np.float32),
            np.ascontiguousarray(neural,np.float32),np.ascontiguousarray(profiles,np.float32),dest,result]
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'reader.so'
        # Keep fast math local to this object. Linking with it enables
        # flush-to-zero in the Python process when the shared library loads.
        obj = str(lib) + '.o'
        subprocess.run(['g++','-O3','-std=c++17','-ffast-math','-march=native','-fPIC','-c','src/reader_response.cpp','-o',obj],check=True)
        subprocess.run(['g++','-shared',obj,'-o',str(lib)],check=True)
        fn=ctypes.CDLL(str(lib)).reader_response
        fn.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*len(arrays)
        fn.restype=None
        fn(len(ctx),int(c.max())+1,*(x.ctypes.data for x in arrays))
    if not np.isfinite(result).all():raise ValueError('Nonfinite input features')
    return result


def build(hidden=False):
    splits=['train','test']+(['official_test'] if hidden else [])
    ctx,p,c=corpus(splits)
    early=json.loads((ROOT/'early.json').read_text())
    assert early['sha256']==digest(ROOT/'early.npy') and not early['ip2'] and early['last_day']==11
    prev=np.load(DATA/'transitions/previous.npy')[:len(ctx)]
    off=np.load(DATA/'transitions/offsets.npy')[:len(ctx)+1]
    prob=np.load(ROOT/'structural/pred.npy')[:off[-1]]
    neural=np.concatenate([np.load(ROOT/'early.npy')]+[priors(s)[0] for s in splits[1:]])
    profiles=np.concatenate([np.load(V9/f'profiles_{s}.npy',mmap_mode='r') for s in splits])
    rows=np.flatnonzero(ctx[:,2]//86400>=12)
    if hidden:
        # Include the complete development period to check prefix invariance.
        rows=rows[ctx[rows,2]//86400>=15]
    print('Generating',len(rows),len(c),flush=True)
    z=response(ctx,p,c,prev,off,prob,neural,profiles,rows)
    ptr=np.r_[0,np.diff(p)[rows].cumsum()]
    if hidden:
        ndev=len(load('test','ctx'))
        np.testing.assert_array_equal(rows[:ndev],np.arange(ndev)+len(load('train','ctx')))
        old=np.load(V9/'response_test.npy',mmap_mode='r')
        for start in range(0,len(old),500000):
            stop=min(start+500000,len(old))
            np.testing.assert_array_equal(z[start:stop].astype('f2'),old[start:stop])
        print('Verified unchanged dev prefix',len(old),flush=True)
    for split in (['official_test'] if hidden else ['train','test']):
        path=V9/f'response_{split}.npy'
        if path.exists():raise FileExistsError(path)
        size=len(load(split,'cand'))
        dest=np.lib.format.open_memmap(path.with_suffix('.partial.npy'),mode='w+',dtype=np.float16,shape=(size,18))
        base=sum(len(load(s,'ctx')) for s in splits[:splits.index(split)])
        index=np.flatnonzero((rows>=base)&(rows<base+len(load(split,'ctx'))))
        local=load(split,'ptr')
        for start in range(0,len(index),30000):
            ix=index[start:start+30000]
            w=np.diff(ptr)[ix]
            offset=np.r_[0,w.cumsum()]
            pos=np.repeat(local[rows[ix]-base]-offset[:-1],w)+np.arange(offset[-1])
            dest[pos]=z[ptr[ix[0]]:ptr[ix[-1]+1]].astype('f2')
        dest.flush()
        assert np.isfinite(dest).all()
        path.with_suffix('.partial.npy').replace(path)
        print(split,dest.shape,flush=True)

if __name__=='__main__':build('--hidden' in sys.argv)
