"""Compare two locally reloaded full-dev exports, preserving matched impression groups."""
import argparse
import json
from pathlib import Path
import numpy as np
from cache_mind import OUT
from compare_transfer import change


def read_auc(filename,ctx,ptr,y):
    # Only positive ranks enter the exact macro impression AUC.
    ranks=np.zeros(len(y),np.int16)
    with filename.open('rb') as f:
        for i,line in enumerate(f):
            imp,values=line.rstrip().split(b' ',1)
            a,b=ptr[i:i+2]
            row=np.fromstring(values[1:-1].decode('ascii'),sep=',',dtype=np.int16)
            if int(imp)!=ctx[i,0] or len(row)!=b-a:
                raise ValueError(f'Row mismatch at {i}')
            ranks[a:b]=row
    if (ranks<1).any():
        raise ValueError('Missing predictions')
    positives=np.add.reduceat(y,ptr[:-1],dtype=np.int64)
    total_ranks=np.add.reduceat(y*ranks,ptr[:-1],dtype=np.int64)
    width=np.diff(ptr)
    return (width*positives-total_ranks-positives*(positives-1)/2)/(positives*(width-positives))


def compare(a,b,cache):
    ctx,p,y,c=[np.load(cache/'test'/f'{key}.npy',mmap_mode='r') for key in ('ctx','ptr','labels','cand')]
    seen=np.bincount(np.load(cache/'train/cand.npy',mmap_mode='r'),minlength=int(c.max())+1)>0
    unseen_count=np.add.reduceat(~seen[c],p[:-1],dtype=np.int64)
    old,new=[read_auc(d/'prediction.txt',ctx,p,y) for d in (a,b)]
    for d,values in ((a,old),(b,new)):
        expected=json.loads((d/'report.json').read_text())['dev']['auc']
        if not np.isclose(values.mean(),expected,rtol=0,atol=1e-10):
            raise ValueError('Export and metric report disagree')
    groups={'all':np.ones(len(ctx),bool),'all_seen':unseen_count==0,'some_unseen':unseen_count>0,
            'majority_unseen':2*unseen_count>np.diff(p),'width_le_5':np.diff(p)<=5,
            'width_6_to_20':(np.diff(p)>5)&(np.diff(p)<=20),'width_gt_20':np.diff(p)>20}
    result={}
    for name,ix in groups.items():
        if ix.sum()<2:
            continue
        result[name]=dict(base=old[ix].mean(),new=new[ix].mean(),**change(ctx[ix,1],new[ix]-old[ix]))
    report=dict(base=str(a),candidate=str(b),groups=result)
    (b/'matched_dev.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('candidate',type=Path)
    p.add_argument('--cache',type=Path,default=OUT)
    a=p.parse_args()
    compare(a.base,a.candidate,a.cache)
