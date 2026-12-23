"""Strictly causal article statistics from estimated interest after return visits."""
import argparse,ctypes,json,sys,tempfile,subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.transition_features import DATA, corpus
from scripts.residual_tree import load,ROOT


def aggregate(ctx,p,c,prev,off,prob,cutoff):
    rows=np.flatnonzero(prev>=0)
    if len(p)!=len(ctx)+1 or p[-1]!=len(c) or off[-1]!=len(prob) or len(prev)!=len(ctx) or len(off)!=len(p):
        raise ValueError('Invalid sizes')
    if (not np.all(ctx[prev[rows],2]<ctx[rows,2]) or not np.array_equal(ctx[prev[rows],1],ctx[rows,1])
            or not np.array_equal(np.diff(off)[rows],np.diff(p)[prev[rows]]) or
            not np.isfinite(prob).all() or np.any((prob<0)|(prob>1))):
        raise ValueError('Invalid transition')
    time=np.ascontiguousarray(ctx[:,2],np.int32)
    order=time.argsort(kind='stable').astype(np.int32)
    result=np.zeros((len(c),16),np.float32)
    args=[time,np.ascontiguousarray(p,np.int64),np.ascontiguousarray(c,np.int32),order,
          np.ascontiguousarray(prev,np.int32),np.ascontiguousarray(off,np.int64),
          np.ascontiguousarray(prob,np.float32),result]
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(__file__).resolve().parents[1]/'src/estimated_interest.cpp'
        lib=Path(tmp)/'estimate.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(src),'-o',str(lib)],check=True)
        fn=ctypes.CDLL(str(lib)).estimated
        fn.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*len(args)
        fn.restype=None
        fn(len(ctx),int(c.max())+1,cutoff,*(x.ctypes.data for x in args))
    return result


def run(folder,model,out):
    out.mkdir(parents=True,exist_ok=False)
    splits=['train','test','official_test']
    ctx,p,c=corpus(splits)
    prev,off=[np.load(folder/(s+'.npy'),mmap_mode='r') for s in ('previous','offsets')]
    cutoff=json.loads((model/'report.json').read_text())['last_day']
    assert cutoff==11
    prob=np.load(model/'pred.npy')
    print('Aggregating',len(prob),'observations',flush=True)
    score=aggregate(ctx,p,c,prev,off,prob,cutoff)
    start=0
    for split in splits:
        stop=start+len(load(split,'cand'))
        value=score[start:stop].astype(np.float16)
        if not np.isfinite(value).all():
            raise ValueError('Nonfinite statistics')
        np.save(out/f'{split}.npy',value)
        print(split,value.shape,flush=True)
        start=stop


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=DATA/'transitions')
    p.add_argument('--model',type=Path,default=ROOT/'structural')
    p.add_argument('--out',type=Path,default=DATA/'estimated')
    run(**vars(p.parse_args()))
