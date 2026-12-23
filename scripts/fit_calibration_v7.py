"""Test nonlinear calibration on day 14 and full dev with a fixed day-12 fit."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.audit_return_calibration import construct,corpus,DATA,ROOT,load
from scripts.residual_tree import FeatureSet,extra_features,sample,paired_objective,row_auc
from scripts.score_v6 import dev_scores,full_metrics
from scripts.compare_transfer import change
from scripts.stage_submission import digest
from scripts.fast_tree import TreeScorer

OUT=ROOT.parent/'v7_return_calibration/learned'

def build():
    cfg=json.loads((ROOT/'early.json').read_text())
    assert cfg['last_day']==11 and not cfg['ip2'] and cfg['sha256']==digest(ROOT/'early.npy')
    ctx,p,c=corpus(['train','test'])
    prev=np.load(DATA/'transitions/previous.npy')[:len(ctx)]
    off=np.load(DATA/'transitions/offsets.npy')[:len(ctx)+1]
    prob=np.load(ROOT/'structural/pred.npy')[:off[-1]]
    early=np.load(ROOT/'early.npy')
    v5=dev_scores()
    evidence=construct(ctx,p,c,prev,off,prob,np.concatenate([early,v5]))
    assert np.isfinite(evidence).all()
    for split,base,z in [('train',early,evidence[:len(early)]),('test',v5,evidence[len(early):])]:
        extras=extra_features(split,dict(revisit=True,omission=True))
        yield FeatureSet(split,base,extras={**extras,'calibrated':z},robust=True)

def fit(data,out,until=12,trees=75):
    import lightgbm as lgb
    labels=load('train','labels')
    day=data.ctx[:,2]//86400
    rows=np.flatnonzero((day>=12)&(day<=until)&(data.width>2))
    ix=sample(data.ptr,labels,rows,3,1729)
    x,names=data.matrix(ix,np.repeat(rows,4))
    print('Fitting',x.shape,flush=True)
    offset=data.logits[ix].astype('d')
    y=labels[ix]
    assert (y.reshape(-1,4)[:,0]==1).all() and not y.reshape(-1,4)[:,1:].any()
    train=lgb.Dataset(x,label=y,feature_name=names)
    params=dict(objective=paired_objective(4,offset),metric='None',num_threads=12,
                num_leaves=31,min_data_in_leaf=1400,max_bin=63,learning_rate=.075,
                lambda_l2=80.,feature_fraction=.75,seed=1729,force_col_wise=True,verbosity=-1)
    model=lgb.train(params,train,num_boost_round=trees)
    model.save_model(str(out/'model.txt'))
    gain=dict(sorted(zip(names,model.feature_importance('gain').tolist()),key=lambda x:-x[1]))
    (out/'gain.json').write_text(json.dumps(gain,indent=2))
    print(list(gain.items())[:10],flush=True)
    return model

def predict(data,rows,model):
    result=[]
    scorer=None
    for start in range(0,len(rows),12000):
        r=rows[start:start+12000]
        w=data.width[r]
        off=np.r_[0,w.cumsum()]
        ix=np.repeat(data.ptr[r]-off[:-1],w)+np.arange(off[-1])
        x,names=data.take(ix,np.repeat(r,w))
        if scorer is None:
            scorer=TreeScorer([model],names)
            np.testing.assert_array_equal(scorer(x[:10000])[0],model.predict(x[:10000],raw_score=True,num_threads=4).astype('f'))
        result.append(scorer(x)[0])
    return np.concatenate(result)

def audit(data,model,split,out):
    temporal=split=='train'
    p,ctx,w=data.ptr,data.ctx,data.width
    rows=np.flatnonzero((w>2)&(ctx[:,2]//86400>=14))
    z=predict(data,rows,model)
    np.save(out/f'{split}_delta.npy',z)
    old_delta=np.load(ROOT/'omission12'/('delta14.npy' if temporal else 'dev_delta.npy'))
    labels=load(split,'labels')
    if temporal:
        idx=np.repeat((w>2)&(ctx[:,2]//86400==14),w)
        ptr=np.r_[0,w[rows].cumsum()]
        y=labels[idx]
        old=row_auc(ptr,y,data.logits[idx]+old_delta)
        new=row_auc(ptr,y,data.logits[idx]+z)
        np.testing.assert_allclose(old.mean(),.7638392380931925,rtol=0,atol=1e-10)
        seen=np.bincount(data.ids[np.repeat(ctx[:,2]//86400<=12,w)],minlength=int(data.ids.max())+1)>0
        cold=2*np.add.reduceat(seen[data.ids[idx]],ptr[:-1],dtype=np.int32)<w[rows]
        return dict(auc=new.mean(),**change(ctx[rows,1],new-old),cold=(new-old)[cold].mean())
    ids=data.ids
    seen=np.bincount(load('train','cand'),minlength=int(ids.max())+1)>0
    cold=2*np.add.reduceat(seen[ids],p[:-1],dtype=np.int32)<w
    old=np.load(ROOT.parent/'v6_selected/recheck/scores.npy')
    ref=full_metrics(p,labels,old)
    nonpair=np.repeat(w>2,w)
    result=[]
    for alpha in [.28,.55,.8]:
        scores=old.copy()
        scores[nonpair]+=np.float32(alpha)*(z-old_delta)
        metrics=full_metrics(p,labels,scores)
        d=metrics[:,0]-ref[:,0]
        result.append(dict(alpha=alpha,metrics=metrics.mean(0).tolist(),**change(ctx[:,1],d),cold=d[cold].mean(),
                           late=d[ctx[:,2]%86400>=17*3600].mean(),empty=d[ctx[:,3]==0].mean()))
    return result

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    full=parser.parse_args().full
    if full:
        OUT=OUT.parent/'learned14'
    OUT.mkdir(exist_ok=False)
    (OUT/'config.json').write_text(json.dumps(dict(until=14 if full else 12,trees=130 if full else 75)))
    train,dev=build()
    model=fit(train,OUT,14,130) if full else fit(train,OUT)
    for split,data in [('train',train),('test',dev)]:
        if full and split=="train": continue
        result=audit(data,model,split,OUT)
        print(split,result,flush=True)
        (OUT/f'{split}.json').write_text(json.dumps(result,indent=2))
