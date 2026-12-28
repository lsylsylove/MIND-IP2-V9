"""Check day-by-day impact without treating unlabeled ranking changes as AUC."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.select_v10 import SELECTED,V9,load,cold_rows,change,digest
from scripts.metrics_v10 import metrics

def top(ptr,z):
    result=[]
    for start in range(0,len(ptr)-1,30000):
        p=ptr[start:start+30001]
        s=z[p[0]:p[-1]]
        offsets=p-p[0]
        peak=np.maximum.reduceat(s,offsets[:-1])
        hits=np.flatnonzero(s==np.repeat(peak,np.diff(p)))
        result.append(hits[np.searchsorted(hits,offsets[:-1])]+p[0])
    return np.concatenate(result)

def audit(split):
    dev=split=='test'
    tag='recheck' if dev else split
    p,c,ctx=[load(split,k) for k in ['ptr','cand','ctx']]
    w=np.diff(p)
    cold=cold_rows(c,p,15)
    old,new=[np.load(f/tag/'scores.npy',mmap_mode='r') for f in (V9,SELECTED)]
    assert len(old)==len(new)==p[-1]
    np.testing.assert_array_equal(old[np.repeat(w<=2,w)],new[np.repeat(w<=2,w)])
    diff=top(p,old)!=top(p,new)
    if dev:
        y=load(split,'labels')
        prior,updated=metrics(p,y,old),metrics(p,y,new)
        for root,m in ((V9,prior),(SELECTED,updated)):
            ref=json.loads((root/tag/'report.json').read_text())['dev']
            np.testing.assert_allclose(m.mean(0),[ref[k] for k in ('auc','mrr','ndcg5','ndcg10')],atol=1e-10,rtol=0)
        auc=updated[:,0]-prior[:,0]
    day=ctx[:,2]//86400
    groups=[('all',w>=1),('pairs',w==2),('cold_larger',cold&(w>2)),('warm_larger',(~cold)&(w>2))]
    groups.extend((f'day_{d}',day==d) for d in np.unique(day))
    if dev:groups.extend((f'hour_{h}',ctx[:,2]%86400//3600==h) for h in range(24))
    result={}
    for k,mask in groups:
        if not mask.any():continue
        r=dict(rows=int(mask.sum()),top1_changed=float(diff[mask].mean()),cold_fraction=float(cold[mask].mean()))
        if dev:
            r.update(auc=updated[mask,0].mean(),**change(ctx[mask,1],auc[mask]))
        result[k]=r
        if not k.startswith('hour'):print(k,r,flush=True)
    (SELECTED/tag/'transfer_v10.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':audit(sys.argv[1])
