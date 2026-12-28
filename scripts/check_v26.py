"""Require transfer with refreshed histories on both labeled controls."""
from pathlib import Path
import numpy as np
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.check_interest_v25 import V25,V24,reference,refresh,latebase,measure,select,R,digest
from scripts.matched_interest_v26 import V26
ALPHA=(.20,.45,.75)
def evaluate():
    res={}
    for day in (14,15):
        ctx,p,y,w,cold,z=reference(day)
        a=np.load(V26/f'pred_{day}.npy')
        m=np.repeat(w>2,w)
        values=[]
        for col in range(a.shape[1]):
            for alpha in ALPHA:
                v=np.zeros_like(z)
                v[m]=alpha*a[:,col]
                values.append(v)
        res[str(day)]=measure(str(day),ctx,p,y,w,cold,z,values)
        if day==14:
            late=ctx[:,2]%86400>=17*3600
            mask=np.repeat(late,w)
            res['late']=measure('late',ctx[late],np.r_[0,w[late].cumsum()],y[mask],w[late],cold[late],latebase(),[d[mask] for d in values])
            res['refreshed14']=measure('refreshed14',ctx,p,y,w,cold,refresh(z),values)
        else:res['original']=measure('original',ctx,p,y,w,cold,z-np.load(R/'v12/updated_history_delta.npy'),values)
    (V26/'grid.json').write_text(json.dumps(res,indent=2))
    valid=[]
    for j,row in enumerate(res['refreshed14']):
        controls=[res[k][j] for k in ('14','15','original','refreshed14')]
        if (min(min(x['gains']+[x['all']['ci95'][0],x['cold']['delta']]) for x in controls)>0
            and min(x['wide']['delta'] for x in controls)>=0
            and res['late'][j]['all']['delta']>0 and res['14'][j]['coldwide']['ci95'][0]>0):
            valid.append(j)
    print('Eligible',valid)
    if valid:
        j=max(valid,key=lambda i:min(res[k][i]['all']['ci95'][0] for k in ('14','15','original','refreshed14')))
        keys=[V26/'model.pt',V26/'grid.json',V24/'choice.json',V25/'lexical.json',Path(__file__),Path('scripts/interest_v25.py'),Path('scripts/matched_interest_v26.py'),Path('scripts/refit_v26.py')]
        choice=dict(index=j,column=j//3,alpha=ALPHA[j%3],dev=res['15'][j]['scores'],sha={str(k):digest(k) for k in keys})
        (V26/'choice.json').write_text(json.dumps(choice,indent=2))
        print('Selected',j,choice['dev'])
if __name__=='__main__':evaluate()
