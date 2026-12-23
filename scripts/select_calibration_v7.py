"""Compare predeclared mixes on dev, holding V6 pair handling fixed."""
import sys,json,argparse
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.score_calibration_v7 import BASE,RUNS,digest,load,get_scores
from scripts.score_v6 import full_metrics
from scripts.compare_transfer import change

OUT=BASE.parent/'v7_selected'
def inputs(split):
    sel=json.loads((BASE/'selection.json').read_text())
    base=sum(w*get_scores(k,split,sel['models'][k]) for k,w in sel['base'].items())
    extra=str(BASE.parent/'fusion_revisit_v6')
    nn=get_scores(extra,split,sel['models'][extra])
    folder=BASE/('recheck' if split=='test' else split)
    scores=np.load(folder/'scores.npy',mmap_mode='r')
    w=np.diff(load(split,'ptr'))
    mask=np.repeat(w>2,w)
    original=sum(weight*np.load(folder/(name+'_delta.npy'),mmap_mode='r') for name,weight in sel['trees'].items())
    np.testing.assert_array_equal((np.float32(.6)*base+np.float32(.4)*nn)[mask]+original,scores[mask])
    return base,nn,original,scores,mask

def mix(inputs,correction,cfg):
    base,nn,original,scores,mask=inputs
    f=cfg['neural']
    v=base*np.float32(1-f)+nn*np.float32(f)
    v[mask]+=np.float32(cfg['old'])*original+np.float32(cfg['alpha'])*correction
    v[~mask]=scores[~mask]
    return v

def options():
    for f,old,alpha in [(.4,.5,.4),(.4,.3,.55),(.4,0,.7),(.25,.25,.6),(.25,0,.75),
                        (.25,0,.90),(.1,0,.8),(.1,0,1.),(0.,0.,1.),(.4,0,.85)]:
        yield dict(neural=f,old=old,alpha=alpha)

def select(single):
    data=inputs('test')
    p,y,ctx,ids=[load('test',k) for k in ['ptr','labels','ctx','cand']]
    w=np.diff(p)
    seen=np.bincount(load('train','cand'),minlength=int(ids.max())+1)>0
    cold=2*np.add.reduceat(seen[ids],p[:-1],dtype=np.int32)<w
    ref=full_metrics(p,y,data[3])
    np.testing.assert_allclose(ref[:,0].mean(),.7972400067467545,atol=1e-10,rtol=0)
    first=np.load(RUNS[0]/'test_delta.npy')
    second=np.load(RUNS[1]/'test_delta.npy') if not single else first
    result=[]
    for frac in ([0.] if single else [0.,.5,1.]):
        correction=(1-frac)*first+frac*second
        for opt in options():
            scores=mix(data,correction,opt)
            m=full_metrics(p,y,scores)
            d=m[:,0]-ref[:,0]
            row=dict(**opt,full=frac,**dict(zip(['auc','mrr','ndcg5','ndcg10'],m.mean(0))),
                     **change(ctx[:,1],d),cold=d[cold].mean(),late=d[ctx[:,2]%86400>=17*3600].mean(),
                     empty=d[ctx[:,3]==0].mean(),wide=d[w>40].mean())
            print(frac,opt,*(round(row[k],6) for k in ['auc','cold','late','empty','wide']),flush=True)
            result.append(row)
    if single:
        (RUNS[0]/'grid.json').write_text(json.dumps(result,indent=2))
        return
    eligible=[r for r in result if min(r[k] for k in ['cold','late','wide','empty','delta'])>0
              and r['mrr']>ref[:,1].mean() and r['ndcg5']>ref[:,2].mean() and r['ndcg10']>ref[:,3].mean()]
    win=max(eligible,key=lambda x:x['auc'])
    print('Selected',win,flush=True)
    OUT.mkdir(exist_ok=False)
    (OUT/'grid.json').write_text(json.dumps(result,indent=2))
    win['base_sha256']=digest(BASE/'selection.json')
    win['model_sha256']={str(k):digest(k/'model.txt') for k in RUNS}
    win['dev_sha256']={str(k):digest(k/'test_delta.npy') for k in RUNS}
    (OUT/'selection.json').write_text(json.dumps(win,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--single',action='store_true')
    select(p.parse_args().single)
