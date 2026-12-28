"""Audit the effect of different routing weights on the same labeled inputs."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.select_v12 import load,cold_rows,metrics,correction,V12,adjust,personal
from scripts.select_v11 import adjustment,SEEDS
from scripts.select_v10 import correction as v10
from scripts.support_response_v15 import combine,shrink,support
from scripts.route_response_v15 import route
from scripts.route_offset_v21 import variants
from scripts.compare_transfer import change
R=V12.parent
V22=R/'v22'

def get(i,split='test'):
    path=R/f'v{i}_selected'/('recheck' if split=='test' else split)/'scores.npy' if i<=12 else R/f'v{i}'/f'candidate_{split}.npy'
    return np.load(path,mmap_mode='r')

def reroute():
    w=np.diff(load('test','ptr'))
    cold=cold_rows(load('test','cand'),load('test','ptr'),15)
    m=np.repeat(w>2,w)
    cond,gate,direct=np.load(R/'v10/replayed_test.npy',mmap_mode='r')
    feats=sum(np.load(R/f'v11/net{s}/dev.npy') for s in SEEDS)/len(SEEDS)
    profile=correction(15,json.loads((V12/'linear.json').read_text()))
    hist=np.load(V12/'updated_history_delta.npy')
    known=personal('test')[m]
    prior=shrink(combine(np.load(R/'v15/parts_15.npy',mmap_mode='r'),w,3),w,support(15),5.)
    ctrl=np.load(R/'v15/controlled_delta_15.npy')
    z16=np.load(R/'v16/pred_15.npy',mmap_mode='r')[:,1]
    raw=np.load(R/'v21/pred_15.npy',mmap_mode='r')
    cfg=json.loads((R/'v10_selected/selection.json').read_text())
    for label,group in [('actual',cold),('familiar',w<0),('novel',w>2)]:
        active=np.repeat(group,w)
        s=get(9).copy()
        scores={9:s+hist}
        s[m]+=v10(gate,direct,cond,active,cfg)[m]
        scores[10]=s+hist
        s[m]+=adjustment(feats,active[m],.35,.8)
        scores[11]=s+hist
        s+=hist
        s[m]=adjust(s[m],.85,known,profile,active[m],.25,.75)
        scores[12]=s.copy()
        s+=.25*np.load(R/'v14/net_delta15.npy')
        scores[14]=s.copy()
        s+=route(group,w,ctrl,prior)
        scores[15]=s.copy()
        s+=np.where(np.repeat((w<=40)|group,w),.4*z16,0.)
        scores[16]=s.copy()
        s+=list(variants(raw,w,group))[3]
        scores[21]=s
        if label=='actual':
            for i in scores:np.testing.assert_array_equal(scores[i],get(i)+hist if i<=11 else get(i))
        yield label,scores

def run():
    ctx,p,y=[load('test',k) for k in ('ctx','ptr','labels')]
    w=np.diff(p)
    results={}
    for label,scores in reroute():
        results[label]={}
        first=last=None
        for i,a in scores.items():
            v=metrics(p,y,a)
            if first is None:first=last=v
            gap=v[:,0]-last[:,0]
            stat=dict(scores=v.mean(0).tolist(),gain=change(ctx[:,1],gap),wide=change(ctx[w>40,1],gap[w>40]),joint=change(ctx[:,1],v[:,0]-first[:,0]))
            print(label,i,round(v[:,0].mean(),7),round(1e6*gap.mean()),round(1e6*gap[w>40].mean()),flush=True)
            results[label][i]=stat
            last=v
    (V22/'counterfactual.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':run()
