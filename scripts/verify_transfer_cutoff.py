"""Check whether a novelty cohort reflects all articles seen by the trained component."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.residual_tree import load,ROOT


def unseen_at_fit(train_time,train_ptr,train_ids,query_time,query_ptr,query_ids,*,cutoff,fit_end):
    if cutoff<fit_end:
        raise ValueError('Novelty cutoff precedes the last supervised training timestamp')
    if not len(query_time) or np.any(query_time<=cutoff):
        raise ValueError('Query must be later than the reference period')
    for times,p,c in [(train_time,train_ptr,train_ids),(query_time,query_ptr,query_ids)]:
        if len(times)+1!=len(p) or p[0] or p[-1]!=len(c) or np.any(np.diff(p)<=0) or np.any(c<0):
            raise ValueError('Inconsistent candidate offsets')
    used=train_time<=cutoff
    if not used.any() or fit_end>cutoff or not np.any(train_time==fit_end):
        raise ValueError('Unknown fit end')
    past=train_ids[np.repeat(used,np.diff(train_ptr))]
    seen=np.bincount(past,minlength=int(query_ids.max())+1)>0
    w=np.diff(query_ptr)
    return 2*np.add.reduceat(seen[query_ids],query_ptr[:-1],dtype=np.int32)<w


def audit():
    t=load('train','ctx')[:,2]
    p=load('train','ptr')
    ids=load('train','cand')
    train=(t//86400==12)&(np.diff(p)>2)
    day14=(t//86400==14)&(np.diff(p)>2)
    w=np.diff(p)[day14]
    path=ROOT.parent/'v13/holdout/run7941/config.json'
    cfg=json.loads(path.read_text())
    cutoff=(cfg['last_day']+1)*86400-1
    mask=unseen_at_fit(t,p,ids,t[day14],np.r_[0,w.cumsum()],ids[np.repeat(day14,np.diff(p))],
                       cutoff=cutoff,fit_end=int(t[train].max()))
    raw=json.loads((path.parents[2]/'raw_cutoffs.json').read_text())
    assert mask.sum()==raw['cold'] and (mask&(w>40)).sum()==raw['cold_long']
    late=day14&(t%86400>=17*3600)
    early=day14&~late
    ix=np.repeat(late,np.diff(p))
    late_mask=unseen_at_fit(t,p,ids,t[late],np.r_[0,np.diff(p)[late].cumsum()],ids[ix],
                 cutoff=14*86400+17*3600-1,fit_end=int(t[early].max()))
    assert late_mask.sum()==raw['after_training_cold']
    print('Verified',len(mask),int(mask.sum()),int((mask&(w>40)).sum()),int(late_mask.sum()))

if __name__=='__main__':audit()
