"""Check paired ranking changes after standardizing dev to observed test covariates.
No hidden labels or predictions are read. This is a sensitivity analysis.
"""
import argparse
import json
from pathlib import Path
import numpy as np

if __package__:
    from .cache_mind import OUT
    from .compare_transfer import change
else:
    from cache_mind import OUT
    from compare_transfer import change


def group(cache,split,seen):
    root=cache/split
    read=lambda key:np.load(root/(key+'.npy'),mmap_mode='r')
    ctx,ptr,cand=read('ctx'),read('ptr'),read('cand')
    width=np.diff(ptr)
    nseen=np.add.reduceat(seen[cand],ptr[:-1],dtype=np.int32)
    w=np.searchsorted([2,5,10,20,40,80],width)
    h=np.searchsorted([0,4,15,50],ctx[:,3])
    return ctx,ptr,w,h,nseen*2<width


def standardize(dev_groups,target_groups,uid,delta):
    size=1+max(dev_groups.max(),target_groups.max())
    source=np.bincount(dev_groups,minlength=size)
    target=np.bincount(target_groups,minlength=size)
    supported=source>0
    mass=target[supported].sum()
    if mass<=0:
        raise ValueError('No shared strata')
    w=(target/source.clip(min=1))[dev_groups]/mass
    avg=w@delta
    within=np.bincount(dev_groups,weights=delta,minlength=size)/source.clip(min=1)
    _,cluster=np.unique(uid,return_inverse=True)
    residual=np.bincount(cluster,weights=w*(delta-within[dev_groups]))
    se=np.linalg.norm(residual)
    return dict(weighted_dev_delta=avg,ci95=[avg-1.96*se,avg+1.96*se],
                effective_rows=1/(w@w),coverage=mass/len(target_groups),
                target_share_below_100_dev_rows=target[source<100].sum()/len(target_groups))


def audit(cache,base,new):
    from compare_exports import read_auc
    seen=np.bincount(np.load(cache/'train/cand.npy',mmap_mode='r'),
                     minlength=len(np.load(cache/'meta.npy',mmap_mode='r')))>0
    ctx,p,w,h,cold=group(cache,'test',seen)
    _,p2,w2,h2,cold2=group(cache,'official_test',seen)
    valid=np.diff(p2)>1
    y=np.load(cache/'test/labels.npy',mmap_mode='r')
    a,b=[read_auc(folder/'prediction.txt',ctx,p,y) for folder in (base,new)]
    for folder,values in ((base,a),(new,b)):
        expected=json.loads((folder/'report.json').read_text())['dev']['auc']
        if abs(values.mean()-expected)>1e-9:
            raise ValueError('Mismatched dev evaluation')
    delta=b-a
    late=ctx[:,2]%86400>=17*3600
    report={'base':str(base),'new':str(new),'dev_majority_unseen_share':cold.mean(),
            'test_majority_unseen_share':cold2[valid].mean()}
    for label,ix in [('early',~late),('late',late),('late_majority_unseen',late&cold)]:
        report[label]=dict(base_auc=a[ix].mean(),candidate_auc=b[ix].mean(),**change(ctx[ix,1],delta[ix]))
    for name,source,target in [('width_history',5*w+h,5*w2+h2),
                               ('width_history_novelty',10*w+2*h+cold,10*w2+2*h2+cold2)]:
        report[name]=standardize(source,target[valid],ctx[:,1],delta)
    (new/'mix_audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('new',type=Path)
    p.add_argument('--cache',type=Path,default=OUT)
    args=p.parse_args()
    audit(args.cache,args.base,args.new)
