"""Combine V8 scores with a frozen V7 prediction using time-separated checks."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.predict_v8 import OUT,ROOT,load,priors,digest
from scripts.score_v6 import full_metrics
from scripts.residual_tree import row_auc
from scripts.compare_transfer import change

V7=ROOT.parent/'v7_selected'
SELECTED=ROOT.parent/'v8_selected'


def pairs(split,base):
    p=load(split,'ptr')
    with np.load(ROOT/f'pair_{split}.npz') as z:
        pos,old=z['pos'],z['score']
    np.testing.assert_array_equal(np.sort(pos,axis=1),p[:-1][np.diff(p)==2,None]+np.arange(2))
    active=old!=0
    np.testing.assert_array_equal(np.sign(old[active]),np.sign(base[pos[active,0]]-base[pos[active,1]]))
    seen=load(split,'exposure')[pos,14].astype('d')
    omission=load(split,'omission')[pos,1].astype('d')
    return pos,old,.5*(seen[:,1]-seen[:,0]),.1*(omission[:,0]-omission[:,1])


def route(scores,signals,mode):
    pos,old,repeat,omission=signals
    margin=old+repeat+(omission if mode=='both' else 0)
    keep=margin!=0
    scores[pos[keep,0]]=margin[keep]
    scores[pos[keep,1]]=-margin[keep]


def inputs(split):
    folder=V7/('recheck' if split=='test' else split)
    ref=np.load(folder/'scores.npy',mmap_mode='r')
    _,start=priors(split)
    w=np.diff(load(split,'ptr'))
    use=np.repeat(w>2,w)
    initial=start[use]
    previous=np.load(ROOT.parent/'v7_return_calibration'/f'calibration_{split}.npy',mmap_mode='r')[1]
    np.testing.assert_array_equal(initial+np.float32(.7)*previous,ref[use])
    p=OUT/f'pred_{split}.npy'
    meta=json.loads(p.with_suffix('.json').read_text())
    assert meta['sha256']==digest(p) and meta['split']==split
    for k,v in meta['weights'].items():assert digest(OUT/k)==v
    for k,v in meta['code'].items():assert digest(Path(k))==v
    nn,tree=np.load(p,mmap_mode='r')
    assert len(nn)==len(previous)
    return ref,use,initial,nn,tree,pairs(split,ref)

def compute(data,cfg):
    ref,use,start,nn,tree,signals=data
    a,b,s=cfg['nn'],cfg['tree'],cfg['scale']
    z=ref.copy()
    z[use]=(1-a-b)*ref[use]+(a+b)*start+s*(a*nn+b*tree)
    route(z,signals,cfg['pair'])
    return z


def options():
    for a,b in [(0.,0.),(.3,0.),(.5,0.),(0.,.5),(0.,1.),(.25,.25),(.25,.5),(.4,.4),(.5,.5)]:
        for s in ([.7,.8] if a+b else [.7]):
            yield dict(nn=a,tree=b,scale=s)


def select():
    data=inputs('test')
    ptr,ctx,y,c=[load('test',k) for k in ['ptr','ctx','labels','cand']]
    w=np.diff(ptr)
    old=full_metrics(ptr,y,data[0])
    np.testing.assert_allclose(old[:,0].mean(),.8004960977820565,rtol=0,atol=1e-10)
    seen=np.bincount(load('train','cand'),minlength=int(c.max())+1)>0
    cold=2*np.add.reduceat(seen[c],ptr[:-1],dtype=np.int32)<w
    p0=load('train','ptr')
    ok=(np.diff(p0)>2)&(load('train','ctx')[:,2]//86400==14)
    ix=np.repeat(ok,np.diff(p0))
    p=np.r_[0,np.diff(p0)[ok].cumsum()]
    yt=load('train','labels')[ix]
    early=np.load(ROOT/'early.npy')[ix]
    previous=np.load(ROOT.parent/'v7_return_calibration/learned/train_delta.npy')
    nn=np.load(OUT/'temporal12/delta.npy')
    tree=np.load(OUT/'trees12/delta.npy')
    control=row_auc(p,yt,early+previous).mean()
    np.testing.assert_allclose(control,.770120823530024,rtol=0,atol=1e-10)
    variants={}
    for name in ['repeat','both']:
        z=data[0].copy()
        route(z,data[-1],name)
        pair=full_metrics(ptr,y,z)[:,0][w==2]
        variants[name]=pair.mean()
    mode=max(variants,key=variants.get)
    print('Pairs',variants,'V7',old[w==2,0].mean(),flush=True)
    if variants[mode]<=old[w==2,0].mean():raise ValueError('Pair regression')
    results=[]
    for opt in options():
        a,b,s=opt['nn'],opt['tree'],opt['scale']
        transfer=row_auc(p,yt,early+(1-a-b)*previous+(s/.7)*(a*nn+b*tree)).mean()-control
        z=compute(data,dict(**opt,pair=mode))
        metrics=full_metrics(ptr,y,z)
        diff=metrics[:,0]-old[:,0]
        info=dict(**opt,pair=mode,transfer=transfer,**dict(zip(['auc','mrr','ndcg5','ndcg10'],metrics.mean(0))),
                  **change(ctx[:,1],diff),cold=diff[cold].mean(),late=diff[ctx[:,2]%86400>=17*3600].mean(),
                  empty=diff[ctx[:,3]==0].mean(),wide=diff[w>40].mean())
        results.append(info)
        print(opt,*(round(info[k],7) for k in ('auc','transfer','cold','late','empty','wide')),flush=True)
    eligible=[r for r in results if min(r[k] for k in ('transfer','cold','late','empty','wide','delta'))>0
              and all(r[k]>=v for k,v in zip(('mrr','ndcg5','ndcg10'),old.mean(0)[1:]))]
    if not eligible:
        (OUT/'rejected.json').write_text(json.dumps(results,indent=2))
        raise ValueError('No consistent improvement')
    best=max(eligible,key=lambda r:r['auc'])
    print('Selected',best,flush=True)
    SELECTED.mkdir(exist_ok=False)
    (SELECTED/'grid.json').write_text(json.dumps(results,indent=2))
    (SELECTED/'selection.json').write_text(json.dumps(dict(**best,v7=digest(V7/'selection.json'),
        dev_prediction=digest(OUT/'pred_test.npy'),pair_checks=variants,code=digest(Path(__file__))),indent=2))

if __name__=='__main__':select()
