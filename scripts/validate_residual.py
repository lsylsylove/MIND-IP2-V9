"""Compare residual corrections with the raw neural model on held-out news."""
import argparse,json
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.residual_tree import FeatureSet, load, row_auc, ROOT, OUT, change, predict, extra_features


def report(split,rows,scores,delta,until,alphas):
    ctx=load(split,'ctx')[rows]
    c,p,y=[load(split,k) for k in ['cand','ptr','labels']]
    w=np.diff(p)[rows]
    offsets=np.r_[0,w.cumsum()]
    ix=np.repeat(p[rows]-offsets[:-1],w)+np.arange(offsets[-1])
    ids,base,y=c[ix],scores[ix],y[ix]
    prev=load('train','ctx')[:,2]//86400<=until
    seen=np.bincount(load('train','cand')[np.repeat(prev,np.diff(load('train','ptr')))],minlength=int(ids.max())+1)>0
    cold=2*np.add.reduceat(seen[ids],offsets[:-1],dtype=np.int32)<w
    old=row_auc(offsets,y,base)
    stats={}
    for a in alphas:
        new=row_auc(offsets,y,base+np.float32(a)*delta)
        parts={}
        for key,mask in [('all',np.ones(len(w),bool)),('cold',cold),('warm',~cold),('small',w<=10),('wide',w>40)]:
            if mask.sum()<2:
                continue
            parts[key]=dict(base=old[mask].mean(),auc=new[mask].mean(),**change(ctx[mask,1],new[mask]-old[mask]))
        stats[str(a)]=parts
        print(a,{k:(v['impressions'],round(v['delta'],6)) for k,v in parts.items()},flush=True)
    return stats


def check(run,mode,threads):
    import lightgbm as lgb
    split='train' if mode=='day14' else 'test'
    data=json.loads((run/'run.json').read_text())
    until=data['args']['until']
    w=np.diff(load(split,'ptr'))
    day=load(split,'ctx')[:,2]//86400
    rows=np.flatnonzero((w>2)&(day>=14))
    if mode=='day14':
        assert until<=13
        scores=np.load(data['args'].get('early',ROOT/'early.npy'))
        delta=np.load(run/'delta14.npy')
    else:
        if mode=='dev':
            blend=json.loads((OUT.parent/'v5_selected/blend.json').read_text())
            scores=sum(weight*np.load(Path(k)/'dev.npy') for k,weight in blend.items())
        else:
            scores=np.load(Path(data['source']['run'])/'dev.npy')
        model=lgb.Booster(model_file=str(run/'model.txt'))
        options=data['args']
        extras=extra_features(split,options)
        data=FeatureSet(split,scores,extras=extras,robust=options.get('robust',False))
        delta=predict(model,data,rows,threads)
        np.save(run/(mode+'_delta.npy'),delta)
    stats=report(split,rows,scores,delta,until,[.25,.5,1.])
    (run/(mode+'_audit.json')).write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('mode',choices=['day14','dev','temporal_dev'])
    p.add_argument('--threads',type=int,default=16)
    check(**vars(p.parse_args()))
