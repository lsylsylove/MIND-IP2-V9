"""Cache feedback for requested rows without reading their labels."""
from pathlib import Path
import numpy as np
import sys,json,subprocess,ctypes,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.build_v8 import ROOT,DATA,load,corpus,digest
from scripts.predict_v8 import priors
V10=ROOT.parent/'v10'
CACHE=DATA.parent/'cache_v10'
V9=ROOT.parent/'v9_selected'

def slate(ctx,p,c,prev,off,prob,base,rows):
    active=np.flatnonzero(prev>=0)
    if (len(ctx)!=len(prev) or len(p)!=len(ctx)+1 or off.shape!=p.shape or p[0] or off[0] or
        p[-1]!=len(c) or off[-1]!=len(prob) or (np.diff(p)<=0).any() or (np.diff(off)<0).any() or
        (np.diff(off)[prev<0]!=0).any() or (prev[active]>=len(ctx)).any() or
        not np.array_equal(np.diff(off)[active],np.diff(p)[prev[active]]) or
        (ctx[prev[active],1]!=ctx[active,1]).any() or (ctx[prev[active],2]>=ctx[active,2]).any() or
        len(c)!=len(base) or c.min()<0 or not np.isfinite(base).all() or not np.isfinite(prob).all() or
        ((prob<0)|(prob>1)).any() or not len(rows) or rows[0]<0 or rows[-1]>=len(ctx) or (np.diff(rows)<=0).any()):
        raise ValueError('Bad feedback input')
    na=int(c.max())+1
    emb=np.random.default_rng(1371).choice(np.array([-1.,1.],np.float32),size=(na,128))
    dest=np.full(len(ctx),-1,np.int64)
    ptr=np.r_[0,np.diff(p)[rows].cumsum()]
    dest[rows]=ptr[:-1]
    out=np.zeros((int(ptr[-1]),20),np.float32)
    t=np.ascontiguousarray(ctx[:,2],np.int32)
    a=[t,np.ascontiguousarray(ctx[:,3],np.int32),np.ascontiguousarray(p,np.int64),
       np.ascontiguousarray(c,np.int32),t.argsort(kind='stable').astype(np.int32),
       np.ascontiguousarray(prev,np.int32),np.ascontiguousarray(off,np.int64),np.ascontiguousarray(prob,np.float32),
       np.ascontiguousarray(base,np.float32),emb,dest,out]
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'slate.so'
        # Keep fast math local to this object. Linking with it enables
        # flush-to-zero in the Python process when the shared library loads.
        obj = str(lib) + '.o'
        subprocess.run(['g++','-std=c++17','-O3','-ffast-math','-march=native','-fPIC','-c','src/slate_feedback.cpp','-o',obj],check=True)
        subprocess.run(['g++','-shared',obj,'-o',str(lib)],check=True)
        fn=ctypes.CDLL(str(lib)).slate_feedback
        fn.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*len(a)
        fn.restype=None
        fn(len(ctx),na,*(x.ctypes.data for x in a))
    return out,ptr

def build(hidden):
    CACHE.mkdir(exist_ok=True)
    splits=['train','test']+(['official_test'] if hidden else [])
    ctx,p,c=corpus(splits)
    early=json.loads((ROOT/'early.json').read_text())
    assert early['last_day']==11 and not early['ip2'] and digest(ROOT/'early.npy')==early['sha256']
    prev=np.load(DATA/'transitions/previous.npy')[:len(ctx)]
    off=np.load(DATA/'transitions/offsets.npy')[:len(ctx)+1]
    prob=np.load(ROOT/'structural/pred.npy')[:off[-1]]
    base=np.concatenate([np.load(ROOT/'early.npy')]+[priors(s)[0] for s in splits[1:]])
    rows=np.flatnonzero((ctx[:,2]//86400>=(15 if hidden else 12)) & (np.diff(p)>2))
    print('Processing',len(rows),'rows',flush=True)
    out,ptr=slate(ctx,p,c,prev,off,prob,base,rows)
    for d in np.unique(ctx[rows,2]//86400):
        ix=np.flatnonzero(ctx[rows,2]//86400==d)
        path=CACHE/f'slate_{d}.npy'
        w=np.diff(ptr)[ix]
        loc=np.r_[0,w.cumsum()]
        if path.exists():
            old=np.load(path,mmap_mode='r')
            assert old.shape==(loc[-1],20)
        else:
            old=None
            dest=np.lib.format.open_memmap(path.with_suffix('.temp.npy'),mode='w+',dtype='f2',shape=(loc[-1],20))
        for i in range(0,len(ix),20000):
            r=ix[i:i+20000]
            index=np.repeat(ptr[r]-loc[i:i+len(r)],w[i:i+len(r)])+np.arange(loc[i],loc[i+len(r)])
            a=out[index].astype('f2')
            if not np.isfinite(a).all():raise ValueError('Nonfinite results')
            sl=slice(loc[i],loc[i+len(r)])
            if old is None:dest[sl]=a
            else:np.testing.assert_array_equal(old[sl],a)
        if old is None:
            dest.flush()
            path.with_suffix('.temp.npy').replace(path)
        print('Verified' if old is not None else 'Saved',d,len(ix),loc[-1],flush=True)

if __name__=='__main__':build('--hidden' in sys.argv)
