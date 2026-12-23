"""Check paired changes grouped by news turnover, time, and dominant pairs."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.select_v8 import SELECTED,V7,load
from scripts.residual_tree import row_auc
from scripts.compare_transfer import change

def audit():
    p,c,y,ctx=[load('test',key) for key in ['ptr','cand','labels','ctx']]
    w=np.diff(p)
    old,new=[row_auc(p,y,np.load(x/'recheck/scores.npy')) for x in [V7,SELECTED]]
    for x,v in [(V7,old),(SELECTED,new)]:
        np.testing.assert_allclose(v.mean(),json.loads((x/'selection.json').read_text())['auc'],atol=1e-10,rtol=0)
    seen=np.bincount(load('train','cand'),minlength=int(c.max())+1)>0
    cold=2*np.add.reduceat(seen[c],p[:-1],dtype=np.int32)<w
    ids=np.sort(c[p[:-1][w==2,None]+np.arange(2)],axis=1)
    _,group,count=np.unique(ids,axis=0,return_inverse=True,return_counts=True)
    top=np.zeros(len(w),bool)
    top[w==2]=group==count.argmax()
    hour=ctx[:,2]%86400//3600
    result={}
    for name,mask in [('all',w>=2),('without_largest_pair',~top),('pairs',w==2),('larger',w>2),
                      ('cold',cold),('cold_without_pairs',cold&(w>2)),('cold_pairs',cold&(w==2)),
                      ('empty',ctx[:,3]==0),('cold_wide',cold&(w>40))]:
        if mask.sum()<2: continue
        diff=(new-old)[mask]
        stat=dict(base=old[mask].mean(),auc=new[mask].mean(),by_user=change(ctx[mask,1],diff))
        if len(np.unique(hour[mask]))>1:stat['by_hour']=change(hour[mask],diff)
        result[name]=stat
        print(name,mask.sum(),round(diff.mean(),7),stat.get('by_hour',{}).get('ci95'),flush=True)
    result['hours']=[dict(hour=int(h),n=int((hour==h).sum()),delta=(new-old)[hour==h].mean()) for h in np.unique(hour)]
    (SELECTED/'recheck/transfer.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':audit()
