"""Out-of-time ablation of corrections derived from past neural scores."""
from pathlib import Path
import json,sys,ctypes,tempfile,subprocess
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.transition_features import DATA,corpus
from scripts.residual_tree import ROOT,load,row_auc
from scripts.compare_transfer import change


def construct(ctx,p,ids,prev,off,prob,neural):
    if (len(p)!=len(ctx)+1 or p[-1]!=len(ids) or len(ids)!=len(neural) or
            len(prev)!=len(ctx) or len(off)!=len(p) or off[-1]!=len(prob)):
        raise ValueError('Mismatched sizes')
    r=np.flatnonzero(prev>=0)
    if (not len(ctx) or p[0]!=0 or off[0]!=0 or (np.diff(p)<=0).any()
            or (np.diff(off)[prev<0]!=0).any() or (prev[r]>=len(ctx)).any()
            or (ids<0).any() or not np.isfinite(neural).all()
            or not np.isfinite(prob).all() or ((prob<0)|(prob>1)).any()
            or not (ctx[prev[r],2]<ctx[r,2]).all() or not (ctx[prev[r],1]==ctx[r,1]).all()
            or not np.array_equal(np.diff(off)[r],np.diff(p)[prev[r]])):
        raise ValueError('Inconsistent past visit')
    t=np.ascontiguousarray(ctx[:,2],np.int32)
    output=np.zeros((len(ids),16),np.float32)
    arrays=[t,np.ascontiguousarray(p,np.int64),np.ascontiguousarray(ids,np.int32),
            t.argsort(kind='stable').astype(np.int32),np.ascontiguousarray(prev,np.int32),
            np.ascontiguousarray(off,np.int64),np.ascontiguousarray(prob,np.float32),
            np.ascontiguousarray(neural,np.float32),output]
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(__file__).resolve().parents[1]/'src/return_calibration.cpp'
        lib=Path(tmp)/'calibrate.so'
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-shared',str(src),'-o',str(lib)],check=True)
        fn=ctypes.CDLL(str(lib)).calibrate_returns
        fn.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*len(arrays)
        fn.restype=None
        fn(len(ctx),int(ids.max())+1,*(arr.ctypes.data for arr in arrays))
    return output


def audit(out):
    out.mkdir(exist_ok=False,parents=True)
    ctx,p,c=corpus(['train'])
    prev=np.load(DATA/'transitions/previous.npy')[:len(ctx)]
    off=np.load(DATA/'transitions/offsets.npy')[:len(ctx)+1]
    prob=np.load(ROOT/'structural/pred.npy')[:off[-1]]
    neural=np.load(ROOT/'early.npy')
    values=construct(ctx,p,c,prev,off,prob,neural)
    w=np.diff(p)
    rows=np.flatnonzero((ctx[:,2]//86400==14)&(w>2))
    ptr=np.r_[0,w[rows].cumsum()]
    ids=np.repeat(p[rows]-ptr[:-1],w[rows])+np.arange(ptr[-1])
    y=load('train','labels')[ids]
    baseline=neural[ids]+np.load(ROOT/'omission12/delta14.npy')
    old=row_auc(ptr,y,baseline)
    np.testing.assert_allclose(old.mean(),.7638392380931925,atol=1e-8)
    data=values[ids]
    print('Base',old.mean(),'Std',data.std(axis=0,dtype='d'),flush=True)
    stats={}
    for i in range(data.shape[1]):
        for alpha in [.25,.75]:
            new=row_auc(ptr,y,baseline+alpha*data[:,i])
            result=change(ctx[rows,1],new-old)
            print(i,alpha,result['delta'],result['ci95'],flush=True)
            stats[f'{i}_{alpha}']=result
    (out/'report.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    audit(ROOT.parent/'v7_return_calibration')
