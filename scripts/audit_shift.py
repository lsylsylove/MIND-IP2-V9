"""Diagnose changes in impression mix without assigning labels to hidden impressions."""
import argparse
import json
from pathlib import Path
import numpy as np
from cache_mind import OUT
from compare_exports import read_auc


def buckets(cache,split):
    root=cache/split
    ctx=np.load(root/'ctx.npy',mmap_mode='r')
    width=np.diff(np.load(root/'ptr.npy',mmap_mode='r'))
    # The only singleton in hidden test has a forced rank, no pairwise comparison.
    width=np.searchsorted([2,5,10,20,40,80,160],width)
    history=np.searchsorted([0,4,15,50,100],ctx[:,3])
    return ctx,width,history


def audit(cache,base,new):
    ctx,w,h=buckets(cache,'test')
    hidden,wh,hh=buckets(cache,'official_test')
    ptr=np.load(cache/'test/ptr.npy',mmap_mode='r')
    y=np.load(cache/'test/labels.npy',mmap_mode='r')
    a,b=[read_auc(d/'prediction.txt',ctx,ptr,y) for d in [base,new]]
    stats={}
    for name,bins in [('width',(w,wh)),('history',(h,hh))]:
        result=[]
        for i in np.unique(bins[0]):
            ix=bins[0]==i
            ix_test=bins[1]==i
            result.append(dict(bucket=int(i),dev_n=int(ix.sum()),test_n=int(ix_test.sum()),
                               dev_share=ix.mean(),test_share=ix_test.mean(),base_dev=a[ix].mean(),
                               new_dev=b[ix].mean(),delta_dev=(b[ix]-a[ix]).mean()))
        stats[name]=result
    stats['hidden_impressions']=len(hidden)
    stats['dev_impressions']=len(ctx)
    stats['width_upper_bounds']=[2,5,10,20,40,80,160,None]
    stats['history_upper_bounds']=[0,4,15,50,100,None]
    (new/'shift.json').write_text(json.dumps(stats,indent=2))
    for key in ('width','history'):
        for row in stats[key]:
            print(key,row['bucket'],*(round(row[k],5) for k in ('dev_share','test_share','base_dev','new_dev','delta_dev')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('new',type=Path)
    p.add_argument('--cache',type=Path,default=OUT)
    a=p.parse_args()
    audit(a.cache,a.base,a.new)
