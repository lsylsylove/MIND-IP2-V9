"""Fit a pairwise residual on temporally out-of-sample neural predictions."""
import argparse, json, time, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cache_mind import OUT
from scripts.compare_transfer import change

ROOT=OUT.parent/'v6'
FEATURES={
    'exposure':list(range(16)),
    'audience':[0,1,2,3,5,7,8,9,10,11,12,13,14,17,19,20,21,22,23],
    'coexposure':[0,1,2,3,4,5,6,7,8,9,10,11,12,15],
    'neighbors':[0,1,2,3,4,6,7,8,9,14,15],
    'containment':list(range(16)),
    'affinity':list(range(16)),
    'visibility':list(range(8)),
}


def load(split,key,cache=OUT):
    return np.load(cache/split/(key+'.npy'),mmap_mode='r')


def extra_features(split,options,cache=OUT):
    extras={k:load(split,k,cache) for k in ('revisit','omission') if options.get(k)}
    if options.get('estimated'):
        directory=Path(options['estimated'])
        extras['estimated']=np.load(directory/f'{split}.npy',mmap_mode='r')
    return extras


def sample(ptr,y,rows,negatives,seed):
    """Draw a uniformly random click and uniform non-clicks per impression."""
    rng=np.random.default_rng(seed)
    pos=np.flatnonzero(y)
    neg=np.flatnonzero(y==0)
    pp=np.searchsorted(pos,ptr)
    pn=ptr-pp
    def pick(ids,off,size):
        width=np.diff(off)[rows]
        if width.min()<1:
            raise ValueError('Need clicks and nonclicks')
        start=off[rows,None]
        return ids[start+rng.integers(0,width[:,None],size=(len(rows),size))]
    return np.concatenate([pick(pos,pp,1),pick(neg,pn,negatives)],axis=1).ravel()


def paired_objective(n,offset):
    from scipy.special import expit
    def objective(raw,data):
        x=(raw+offset).reshape(-1,n)
        prob=expit(x[:,1:]-x[:,:1])
        curvature=prob*(1.-prob)
        g=np.empty_like(x,dtype=np.float32)
        h=np.empty_like(g)
        g[:,0]=-prob.sum(1)
        g[:,1:]=prob
        h[:,0]=curvature.sum(1)
        h[:,1:]=curvature
        return g.ravel(),h.ravel()
    return objective


class FeatureSet:
    def __init__(self,split,scores,cache=OUT,extras=None,robust=False):
        read=lambda k:load(split,k,cache)
        self.ptr,self.ids,self.ctx=map(read,('ptr','cand','ctx'))
        self.meta=np.load(cache/'meta.npy')
        self.arr={k:read(k) for k in FEATURES}
        self.extras=extras or {}
        self.robust=robust
        self.logits=scores
        if len(scores)!=self.ptr[-1] or not np.isfinite(scores).all():
            raise ValueError('Invalid neural logits')
        self.width=np.diff(self.ptr)
        self.avg=np.add.reduceat(scores,self.ptr[:-1])/self.width
        self.peak=np.maximum.reduceat(scores,self.ptr[:-1])
        self.scale=np.sqrt(np.maximum(.0001,np.add.reduceat(scores**2,self.ptr[:-1])/self.width-self.avg**2))

    def take(self,ix,rows):
        m=self.meta[self.ids[ix]]
        ctx=self.ctx[rows]
        centered=self.logits[ix]-self.avg[rows]
        columns=[self.width[rows],ctx[:,3],ctx[:,2]%86400,
                 m[:,2],m[:,3],m[:,4],centered,centered/self.scale[rows],
                 self.logits[ix]-self.peak[rows],self.scale[rows]]
        names=['width','history','clock','title_len','abstract_len','entities','score','z_score','top_gap','scale']
        if self.robust:
            # Lengths and entity counts can act as article identifiers across adjacent days.
            columns=columns[:3]+columns[6:]
            names=names[:3]+names[6:]
        for name,keep in FEATURES.items():
            arr=self.arr[name][ix][:,keep]
            columns.extend(arr.T)
            names.extend(f'{name}_{i}' for i in keep)
        for name,arr in self.extras.items():
            x=arr[ix]
            columns.extend(x.T)
            names.extend(f'{name}_{i}' for i in range(x.shape[1]))
        return np.stack(columns,axis=1,dtype=np.float32),names

    def matrix(self,ix,rows,chunk=250000):
        for start in range(0,len(ix),chunk):
            sl=slice(start,start+chunk)
            batch,names=self.take(ix[sl],rows[sl])
            if not start:
                result=np.empty((len(ix),len(names)),np.float32)
            result[sl]=batch
        return result,names


def row_auc(ptr,y,scores):
    """Macro-AUC under exact MIND tie breaking. Vectorize over positives only."""
    pos=np.flatnonzero(y)
    pp=np.searchsorted(pos,ptr)
    count=np.diff(pp)
    width=np.diff(ptr)
    if (count<=0).any() or (count>=width).any():
        raise ValueError('Invalid AUC group')
    idx=np.repeat(np.arange(len(width)),count)
    result=np.zeros(len(pos),np.float64)
    # Group by width so a handful of long lists do not inflate the whole array.
    limits=np.searchsorted([8,16,32,64,128,256,512],width[idx])
    if len(width) and width.max()>512:
        raise ValueError('Unexpected slate size')
    for group in np.unique(limits):
        indices=np.flatnonzero(limits==group)
        for start in range(0,len(indices),20000):
            sl=indices[start:start+20000]
            r=idx[sl]
            col=np.arange(width[r].max())
            loc=ptr[r,None]+col
            ok=col<width[r,None]
            loc[~ok]=0
            t=pos[sl,None]
            pred=scores[loc]
            wins=(scores[t]>pred) | ((scores[t]==pred) & (t<loc))
            result[sl]=(wins & ok & (y[loc]==0)).sum(axis=1)
    return np.add.reduceat(result,pp[:-1])/(count*(width-count))


def evaluate_delta(split,base,delta,rows,alphas,cache=OUT):
    ptr=load(split,'ptr',cache)
    ctx=load(split,'ctx',cache)[rows]
    w=np.diff(ptr)[rows]
    offsets=np.r_[0,w.cumsum()]
    idx=np.repeat(ptr[rows]-offsets[:-1],w)+np.arange(offsets[-1])
    y=load(split,'labels',cache)[idx]
    ref=base[idx]
    old=row_auc(offsets,y,ref)
    assert len(delta)==len(ref)
    report={}
    for alpha in alphas:
        new=row_auc(offsets,y,ref+np.float32(alpha)*delta)
        stat=dict(base=float(old.mean()),auc=float(new.mean()),**change(ctx[:,1],new-old))
        for label,ix in [('small',w<=10),('middle',(w>10)&(w<=40)),('wide',w>40),('empty',ctx[:,3]==0)]:
            if ix.any():
                stat[label]=float((new-old)[ix].mean())
        report[str(alpha)]=stat
        print(split,alpha,json.dumps(stat),flush=True)
    return report


def predict(model,features,rows,threads,chunk=18000):
    p=features.ptr
    result=[]
    for start in range(0,len(rows),chunk):
        r=rows[start:start+chunk]
        widths=features.width[r]
        off=np.r_[0,widths.cumsum()]
        idx=np.repeat(p[r]-off[:-1],widths)+np.arange(off[-1])
        x,names=features.take(idx,np.repeat(r,widths))
        if model.feature_name()!=names:
            raise ValueError('Model feature mismatch')
        result.append(model.predict(x,raw_score=True,num_threads=threads).astype('f'))
    return np.concatenate(result)


def run(args):
    import lightgbm as lgb
    out=args.out
    out.mkdir(exist_ok=False,parents=True)
    clock=time.monotonic()
    scores=np.load(args.early,mmap_mode='r')
    meta=json.loads(args.early.with_suffix('.json').read_text())
    assert meta['last_day']==11 and not meta['ip2'] and meta['split']=='train'
    extras=extra_features('train',vars(args))
    data=FeatureSet('train',scores,extras=extras,robust=args.robust)
    days=data.ctx[:,2]//86400
    y=load('train','labels')
    rows=np.flatnonzero((days>=12)&(days<=args.until)&(data.width>2))
    n=args.negatives+1
    ix=sample(data.ptr,y,rows,args.negatives,1729)
    print('Training rows',len(rows),'examples',len(ix),flush=True)
    x,names=data.matrix(ix,np.repeat(rows,n))
    offset=np.array(scores[ix],dtype=np.float64)
    labels=y[ix]
    assert (labels.reshape(-1,n)[:,0]==1).all() and not labels.reshape(-1,n)[:,1:].any()
    print('Matrix',x.shape,'seconds',time.monotonic()-clock,flush=True)
    train=lgb.Dataset(x,label=labels,feature_name=names)
    params=dict(objective=paired_objective(n,offset),metric='None',num_threads=args.threads,
                num_leaves=31,min_data_in_leaf=1400,max_bin=63,learning_rate=.075,
                lambda_l2=80.,feature_fraction=.75,seed=1729,force_col_wise=True,
                verbosity=-1)
    def log(env):
        step=env.iteration+1
        if step%20==0:
            print('Tree',step,'seconds',round(time.monotonic()-clock,2),flush=True)
    model=lgb.train(params,train,num_boost_round=args.trees,callbacks=[log])
    model.save_model(str(out/'model.txt'))
    del train,x
    gain=dict(sorted(zip(names,model.feature_importance('gain').tolist()),key=lambda x:-x[1]))
    print('Gain',list(gain.items())[:18],flush=True)
    (out/'run.json').write_text(json.dumps(dict(args=vars(args),source=meta,gain=gain),default=str,indent=2))
    if args.until<=13:
        hold=np.flatnonzero((days==14)&(data.width>2))
        delta=predict(model,data,hold,args.threads)
        np.save(out/'delta14.npy',delta)
        report=evaluate_delta('train',scores,delta,hold,[-.5,.25,.5,1.,1.5])
        (out/'holdout.json').write_text(json.dumps(report,indent=2))
    print('Completed in',time.monotonic()-clock,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--until',type=int,choices=[12,13,14],default=13)
    p.add_argument('--negatives',type=int,default=3)
    p.add_argument('--early',type=Path,default=ROOT/'early.npy')
    p.add_argument('--estimated',type=Path)
    p.add_argument('--robust',action='store_true')
    p.add_argument('--omission',action='store_true')
    p.add_argument('--revisit',action='store_true')
    p.add_argument('--threads',type=int,default=16)
    p.add_argument('--trees',type=int,default=120)
    run(p.parse_args())
