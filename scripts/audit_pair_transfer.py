"""Compare an early-cutoff baseline with a two-item audience preference rule."""
import json
from pathlib import Path
import numpy as np
from cache_mind import OUT
from pair_route import margins
from compare_transfer import change


def audit(path,reference,cache):
    with np.load(path/'data.npz') as data:
        ctx,c,y=data['ctx'],data['c'],data['y']
        score=margins(ctx[:,2],c,data['x'],data['names'].tolist())
    with np.load(reference/'transfer_rows.npz') as ref:
        rows,auc=ref['ctx'],ref['auc'].astype('d')
    results={}
    for split in ['train','test']:
        p=np.load(cache/split/'ptr.npy')
        full=np.load(cache/split/'ctx.npy')
        order=(full[:,2]//86400>11)
        ix=(rows[:,2]//86400==15) if split=='test' else (rows[:,2]//86400<15)
        sub=(ctx[:,2]//86400>11)&((ctx[:,2]//86400==15)==(split=='test'))
        # audit_context concatenates days. Restore original split order by impression ID.
        saved=rows[ix]
        sort=np.argsort(saved[:,0])
        match=sort[np.searchsorted(saved[sort,0],full[order,0])]
        aligned=saved[match]
        width=np.diff(p)[order]
        if not np.array_equal(full[order,:3],aligned) or not np.array_equal(aligned[width==2],ctx[sub,:3]):
            raise ValueError('Mismatched impressions')
        old=auc[ix][match]
        updated=old.copy()
        updated[width==2]=np.where(score[sub]==0,old[width==2],score[sub]*(2*y[sub]-1)>0)
        day=aligned[:,2]//86400
        for d in np.unique(day):
            sel=day==d
            pairs=sel&(width==2)
            results[str(d)]=dict(auc=old[sel].mean(),routed=updated[sel].mean(),
                pairs=int(pairs.sum()),pair_auc=old[pairs].mean(),pair_routed=updated[pairs].mean(),
                **change(aligned[sel,1],updated[sel]-old[sel]))
    print(json.dumps(results,indent=2))
    (path/('paired_'+reference.name+'.json')).write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    import sys
    audit(Path('outputs/rerank/pair_interest'),Path(sys.argv[1]),OUT)
