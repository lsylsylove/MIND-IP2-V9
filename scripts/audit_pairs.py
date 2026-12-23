"""Check two-candidate decisions by forward day. No hidden labels or official submission."""
from pathlib import Path
import argparse
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from cache_mind import OUT


def pair_data(cache,split):
    def array(key):
        return np.load(cache/split/(key+'.npy'),mmap_mode='r')
    p=array('ptr')
    rows=np.flatnonzero(np.diff(p)==2)
    pos=p[rows,None]+np.arange(2)
    ctx=array('ctx')[rows]
    c=array('cand')[pos]
    h=array('hist')[rows,-64:]
    meta=np.load(cache/'meta.npy')
    inputs=[array(k)[pos].astype(np.float32) for k in ('exposure','audience','depth')]
    for j in [0,1]:
        matches=(meta[h,j][:,None,:]==meta[c,j][:,:,None])&(h[:,None,:]>0)
        inputs.append(np.stack([matches.any(-1),matches.sum(-1)/(h!=0).sum(-1,keepdims=True).clip(1),
                                np.log1p(matches.sum(-1)),matches[:,:,-5:].sum(-1)],-1))
    inputs.append(np.log1p(meta[c,2:]))
    semantic=np.load(cache/'semantic.npy',mmap_mode='r')
    stats=[]
    for start in range(0,len(c),1024):
        sl=slice(start,start+1024)
        sim=semantic[c[sl]].astype('f')@semantic[h[sl]].astype('f').transpose(0,2,1)
        stats.append(np.stack([sim.max(-1),sim.sum(-1)/(h[sl]!=0).sum(-1,keepdims=True).clip(1),
                               sim[:,:,-5:].max(-1)],-1))
    inputs.append(np.concatenate(stats))
    x=np.concatenate(inputs,-1).astype('f')
    label=array('labels')[pos[:,0]] if split!='official_test' else None
    return ctx[:,2]//86400,x[:,0]-x[:,1],label,pos


def check(cache,out):
    d,x,y,_=pair_data(cache,'train')
    dv,xv,yv,pos=pair_data(cache,'test')
    report={}
    groups={'full':np.arange(x.shape[1]),'history':np.r_[72:80,83:86],
            'history_and_repeat':np.r_[14:16,72:80,83:86],
            'semantic':np.arange(83,86),'exposure':np.arange(72)}
    for name,cols in groups.items():
        for end in (11,12,13,14):
            use=d<=end
            features=x[use][:,cols]
            sd=features.std(0).clip(.1)
            clf=LogisticRegression(fit_intercept=False,C=.01,max_iter=400)
            clf.fit(features/sd,y[use])
            for day in range(end+1,16):
                xx,yy=(xv,yv) if day==15 else (x[d==day],y[d==day])
                z=clf.decision_function(xx[:,cols]/sd)
                acc=((z>0)==yy).mean()
                report[f'{name}-{end}-{day}']=dict(rows=len(yy),auc=acc,logloss=np.logaddexp(0,z*(1.-2.*yy)).mean())
                print(name,end,day,len(yy),round(acc,6),flush=True)
    out.mkdir(exist_ok=True,parents=True)
    (out/'day_pairs.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=OUT)
    p.add_argument('--out',type=Path,default=Path('outputs/rerank/pairs'))
    a=p.parse_args()
    check(a.cache,a.out)
