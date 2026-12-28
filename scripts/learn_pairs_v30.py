"""Estimate the margin of a low-frequency pair from previous, unlabeled exposures."""
from pathlib import Path
import sys,json
import numpy as np
from sklearn.linear_model import LogisticRegression
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.route_v29 import V29,ROOT,WARM,V14,support,load,quality,digest,get
from scripts.robust_pairs_v29 import resample
from scripts.pair_interest import preceding_mean

V30=V29.parent/'v30'
LIMIT=50
def features(d):
    base,early,n,raw,r=(d[k] for k in ['base','prior','n','raw','returns'])
    early=early.astype('d')
    diff=d['signed']/(r+2.)
    old=np.where(r>0,(np.clip(raw,-1.5,1.5)*10.+d['signed'])/(r+10.),raw)
    # At the same timestamp readers cannot contribute to one another's summaries.
    x=np.stack([early,np.tanh(early),np.sign(early)],1)
    avg=preceding_mean(d['key'],d['ctx'][:,2],x,6.)
    strength=n/(n+12.)
    f=np.column_stack([base,raw,diff,base-old,x,avg,early-avg[:,0],np.tanh(early-avg[:,0])])
    return np.column_stack([f,f*strength[:,None],f*(r>0)[:,None]])

def apply(d,x,cfg):
    z=x@np.array(cfg['coef'])
    return np.where((d['n']<cfg['limit'])&(z!=0),z,d['base'])

def run():
    data=dict(np.load(V29/'review.npz'))
    day=data['ctx'][:,2]//86400
    x=features(data)
    mask=(data['n']<LIMIT)
    train=mask&np.isin(day,[12,13])
    sd=x[train].std(0).clip(.05)
    # No intercept or article-ID parameter. Reverse both articles to negate the score.
    model=LogisticRegression(C=.002,fit_intercept=False,max_iter=200,tol=1e-9).fit(x[train]/sd,data['y'][train])
    cfg=dict(limit=LIMIT,coef=(model.coef_[0]/sd).tolist(),train=int(train.sum()))
    z=apply(data,x,cfg)
    results={}
    for d in [12,13,14,15]:
        k=day==d
        s=quality(data,z,k)
        delta=np.where(z==0,0,((2*data['y']-1)*z>0)-data['ref'])
        s['robust']=resample(data['key'][k],delta[k],mask[k],3000+d)
        print(d,s['score'],s['net'],s['by_pair']['ci95'],s['robust']['bootstrap95'],flush=True)
        results[str(d)]=s
    (V30/'checks.json').write_text(json.dumps(dict(model=cfg,days=results),indent=2))
    passed=all(min(results[d][k]['ci95'][0] for k in ('by_pair','by_reader'))>0 and
        results[d]['robust']['bootstrap95'][0]>0 and results[d]['robust']['worst_leave_one_out']>0 for d in ('14','15'))
    if passed:
        keys=[V30/'checks.json',V29/'review.npz',V29.parent/'v27_selected/selection.json',ROOT/'early.json',
              Path('scripts/pair_review_v29.py'),Path('scripts/route_v29.py'),Path('scripts/robust_pairs_v29.py'),
              Path('scripts/pair_interest.py'),Path(__file__),WARM/'best.pth',WARM/'dev.npy']
        (V30/'choice.json').write_text(json.dumps(dict(cfg=cfg,sha={str(k):digest(k) for k in keys}),indent=2))
    print('Passed',passed,flush=True)
if __name__=='__main__':run()
