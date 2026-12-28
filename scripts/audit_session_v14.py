"""Check the no-refresh dev path and pre-specified list-width groups."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.rank_session_v14 import V14,load,metrics,cold_rows,change
from scripts.select_v12 import adjust,personal,correction,V12

def audit():
    p,y,c,ctx=[load('test',key) for key in ('ptr','labels','cand','ctx')]
    w=np.diff(p)
    cold=cold_rows(c,p,15)
    mask=np.repeat(w>2,w)
    cfg=json.loads((V14.parent/'v12_selected/selection.json').read_text())
    base=np.load(V14.parent/'v11_selected/recheck/scores.npy')
    base[mask]=adjust(base[mask],cfg['personal'],personal('test')[mask],
                      correction(15,json.loads((V12/'linear.json').read_text())),np.repeat(cold,w)[mask],cfg['normal'],cfg['novel'])
    old=metrics(p,y,base)
    delta=np.load(V14/'net_delta15.npy')
    results=[]
    for a in (.1,.25,.5):
        m=metrics(p,y,base+a*delta)
        diff=m[:,0]-old[:,0]
        r=dict(weight=a,base=old[:,0].mean(),gains=(m-old).mean(0).tolist())
        for name,group in [('all',w>0),('cold',cold&(w>2)),('small',(w<=10)&(w>2)),('medium',(w>10)&(w<=40)),('wide',w>40)]:
            r[name]=change(ctx[group,1],diff[group])
        print(a,r,flush=True)
        results.append(r)
    (V14/'no_refresh.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':audit()
