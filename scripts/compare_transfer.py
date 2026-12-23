"""Paired changes in mean impression AUC, with user-clustered standard errors."""
import argparse
import json
from pathlib import Path
import numpy as np


def change(uid,difference):
    delta=difference.mean()
    _,group=np.unique(uid,return_inverse=True)
    sums=np.bincount(group,weights=difference-delta)
    if len(sums)<2:
        raise ValueError('Need at least two independent users')
    se=np.sqrt(np.dot(sums,sums)*len(sums)/(len(sums)-1))/len(uid)
    return dict(impressions=len(uid),users=len(sums),delta=delta,
                ci95=[delta-1.96*se,delta+1.96*se])


def compare(base,new):
    with np.load(base/'transfer_rows.npz') as a,np.load(new/'transfer_rows.npz') as b:
        if not np.array_equal(a['ctx'],b['ctx']):
            raise ValueError('Mismatched validation impressions')
        ctx=a['ctx']
        old=a['auc'].astype('d')
        updated=b['auc'].astype('d')
    day=ctx[:,2]//86400
    result={}
    for name,mask in [(str(d),day==d) for d in np.unique(day)]+[('held_out_train_days',day<15)]:
        row=change(ctx[mask,1],updated[mask]-old[mask])
        result[name]=dict(base=old[mask].mean(),candidate=updated[mask].mean(),**row)
    return dict(baseline=str(base),candidate=str(new),results=result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('baseline',type=Path)
    p.add_argument('candidate',type=Path)
    a=p.parse_args()
    result=compare(a.baseline,a.candidate)
    (a.candidate/'paired.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
