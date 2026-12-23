"""Cache strictly earlier evidence for training and production evaluation."""
from pathlib import Path
import sys,subprocess,ctypes,json,tempfile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.score_calibration_v7 import BASE,ROOT,DATA,get_scores,digest,corpus,load,construct
OUT=ROOT.parent/'v8'

def evidence(ctx,p,c,prev,off,prob,neural):
    r=np.flatnonzero(prev>=0)
    if (len(ctx)+1!=len(p) or len(c)!=p[-1] or len(neural)!=len(c) or
        len(ctx)!=len(prev) or len(p)!=len(off) or off[-1]!=len(prob) or p[0] or off[0] or
        (prev[r]>=len(ctx)).any() or (np.diff(off)[prev<0]!=0).any() or (np.diff(p)<=0).any() or
        not np.array_equal(np.diff(off)[r],np.diff(p)[prev[r]]) or (c<0).any() or
        not (ctx[prev[r],2]<ctx[r,2]).all() or not (ctx[prev[r],1]==ctx[r,1]).all() or
        not np.isfinite(prob).all() or ((prob<0)|(prob>1)).any() or not np.isfinite(neural).all()):
        raise ValueError('Invalid transition inputs')
    t=np.ascontiguousarray(ctx[:,2],np.int32)
    result=np.zeros((len(c),32),np.float32)
    arrays=[t,np.ascontiguousarray(p,np.int64),np.ascontiguousarray(c,np.int32),
            t.argsort(kind='stable').astype(np.int32),np.ascontiguousarray(prev,np.int32),
            np.ascontiguousarray(off,np.int64),np.ascontiguousarray(prob,np.float32),
            np.ascontiguousarray(neural,np.float32),result]
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'evidence.so'
        subprocess.run(['g++','-O3','-std=c++17','-march=native','-fPIC','-shared','src/return_evidence.cpp','-o',str(lib)],check=True)
        fn=ctypes.CDLL(str(lib)).return_evidence
        fn.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*len(arrays)
        fn.restype=None
        fn(len(ctx),int(c.max())+1,*(x.ctypes.data for x in arrays))
    return result

def build(hidden):
    root=OUT/'features'
    root.mkdir(parents=True,exist_ok=True)
    splits=['train','test']+(['official_test'] if hidden else [])
    cfg=json.loads((ROOT/'early.json').read_text())
    sel=json.loads((BASE/'selection.json').read_text())
    assert cfg['last_day']==11 and not cfg['ip2'] and cfg['sha256']==digest(ROOT/'early.npy')
    def score(s):
        return sum(w*get_scores(k,s,sel['models'][k]) for k,w in sel['base'].items())
    logits=np.concatenate([np.load(ROOT/'early.npy')]+[score(s) for s in splits[1:]])
    ctx,p,c=corpus(splits)
    prev=np.load(DATA/'transitions/previous.npy')[:len(ctx)]
    off=np.load(DATA/'transitions/offsets.npy')[:len(ctx)+1]
    prob=np.load(ROOT/'structural/pred.npy')[:off[-1]]
    for kind,fn in [('calibrated',construct),('evidence',evidence)]:
        print('Computing',kind,len(c),flush=True)
        table=fn(ctx,p,c,prev,off,prob,logits)
        start=0
        for s in splits:
            stop=start+len(load(s,'cand'))
            dest=root/f'{kind}_{s}.npy'
            a=table[start:stop].astype(np.float16)
            assert np.isfinite(a).all()
            if dest.exists():
                np.testing.assert_array_equal(np.load(dest,mmap_mode='r'),a)
            else:
                tmp=dest.with_suffix('.partial.npy')
                np.save(tmp,a)
                tmp.replace(dest)
            print(dest,a.shape,flush=True)
            start=stop
            del a
        del table

if __name__=='__main__':
    build('--hidden' in sys.argv)
