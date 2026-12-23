"""Learn to estimate prior click rates using already completed repeat visits.

The structural model is supervised only on visits completed by day 11. Its
outputs are never used to rank an earlier visit or the return visit itself.
"""
from pathlib import Path
import argparse,json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.transition_features import DATA, corpus
from scripts.residual_tree import load, ROOT


def indexes(p,prev,off):
    valid=np.flatnonzero(prev>=0)
    widths=np.diff(off)[valid]
    if not np.array_equal(widths,np.diff(p)[prev[valid]]):
        raise ValueError('Transition size mismatch')
    return np.repeat(p[prev[valid]]-off[valid],widths)+np.arange(off[-1])


def fit(folder,out):
    import lightgbm as lgb
    out.mkdir(exist_ok=False,parents=True)
    ctx,p,c=corpus(['train','test','official_test'])
    prev,off,x=[np.load(folder/(s+'.npy'),mmap_mode='r') for s in ('previous','offsets','observations')]
    idx=indexes(p,prev,off)
    time=ctx[:,2]
    r=np.flatnonzero(prev>=0)
    assert (time[prev[r]]<time[r]).all() and (ctx[r,1]==ctx[prev[r],1]).all()
    days=np.repeat(time//86400,np.diff(off))
    train=days<=11
    y=load('train','labels')
    names=['seconds','width','return_width','retained','shared','lost','new','kept_rate',
           'repeat_rate','displays','availability','similar','short','support','mass','strong_mass']
    data=lgb.Dataset(x[train],label=y[idx[train]],feature_name=names)
    params=dict(objective='binary',metric='None',num_threads=14,num_leaves=39,
                min_data_in_leaf=500,max_bin=95,learning_rate=.11,lambda_l2=8,
                feature_fraction=.9,seed=827,force_col_wise=True,verbosity=-1)
    print('Dataset',x.shape,train.sum(),'clicks',int(y[idx[train]].sum()),flush=True)
    model=lgb.train(params,data,num_boost_round=90)
    model.save_model(str(out/'model.txt'))
    gain=dict(sorted(zip(names,model.feature_importance('gain').tolist()),key=lambda x:-x[1]))
    print(gain,flush=True)
    pred=np.empty(len(x),np.float32)
    for start in range(0,len(x),1000000):
        block=slice(start,start+1000000)
        pred[block]=model.predict(x[block],num_threads=14).astype(np.float32)
        if start%5000000==0: print('Predicted',start,flush=True)
    if not np.isfinite(pred).all():
        raise ValueError('Invalid estimates')
    report={'last_day':11,'gain':gain}
    # Diagnostics only. No labels from day 12 onwards enter the learned model or features.
    for d in [12,13,14]:
        test=days==d
        y0=y[idx[test]]
        z=pred[test]
        report[str(d)]=dict(n=len(z),observed=float(y0.mean()),predicted=float(z.mean()),
                             high_n=int((z>.75).sum()),precision=float(y0[z>.75].mean()))
        print(d,report[str(d)],flush=True)
    (out/'report.json').write_text(json.dumps(report,indent=2))
    np.save(out/'pred.npy',pred)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=DATA/'transitions')
    p.add_argument('--out',type=Path,default=ROOT/'structural')
    fit(**vars(p.parse_args()))
