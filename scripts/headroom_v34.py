"""Label-based diagnostic on held-back training impressions. Never for inference."""
import json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.compare_v28 import baseline,metrics,R
from scripts.compare_transfer import change
from scripts.interest_v25 import load,query
V34=R/'v34'

@torch.inference_mode()
def conditional(w,y,s):
    # The true number of clicks is used only for earlier training rows in this diagnostic.
    size=torch.tensor(w,device='cuda')
    scores=torch.tensor(s,device='cuda',dtype=torch.float32)
    index=torch.repeat_interleave(torch.arange(len(w),device='cuda'),size,output_size=len(y))
    count=torch.segment_reduce(torch.tensor(y,device='cuda',dtype=torch.float32),'sum',lengths=size)
    left=-torch.segment_reduce(scores,'max',lengths=size)-20
    right=-torch.segment_reduce(scores,'min',lengths=size)+20
    for step in range(25):
        m=(left+right)*.5
        v=(scores+m[index]).sigmoid()
        low=torch.segment_reduce(v,'sum',lengths=size)<count
        left=torch.where(low,m,left)
        right=torch.where(low,right,m)
    err=(torch.segment_reduce(v,'sum',lengths=size)-count).abs().amax().item()
    assert err<.001
    return v.cpu().numpy()

def previous_bucket(k,t,weight):
    order=np.lexsort((t,k))
    key=k[order]
    time=t[order]
    i=np.arange(len(k))
    boundary=np.r_[True,key[1:]!=key[:-1]]
    first=np.maximum.accumulate(boundary*i)
    limit=np.maximum.accumulate((boundary|np.r_[True,time[1:]!=time[:-1]])*i)
    c=np.r_[0.,weight[order].cumsum(dtype='d')]
    out=np.empty(len(i),'f')
    out[order]=c[limit]-c[first]
    return out

def study():
    ctx,p,y,w,cold,z,_=baseline(14)
    split,rows,ww,pos=query(14)
    assert split=='train'
    np.testing.assert_array_equal(w,ww)
    np.testing.assert_array_equal(load(split,'ctx')[rows],ctx)
    np.testing.assert_array_equal(load(split,'labels')[pos],y)
    article=load(split,'cand')[pos].astype('int64')
    base=metrics(p,y,z)
    t=np.repeat(ctx[:,2]//900,w)
    actual=conditional(w,y,z)
    diff=y-actual
    var=actual*(1.-actual)
    print('Reference',base.mean(0),'articles',len(np.unique(article)),flush=True)
    out={}
    for name,group in [('article',np.zeros(len(w),dtype='i')),('width',np.searchsorted([10,40],w)),
                     ('depth',np.searchsorted([5,10,15,20,30,40,60,80,120],w)),
                     ('history',np.searchsorted([5,30,70],ctx[:,3]))]:
        key=article+np.repeat(group,w)*1000000
        evidence=previous_bucket(key,t,diff)
        precision=previous_bucket(key,t,var)
        result=[]
        for shrink in (5.,20.,80.):
            delta=np.clip(evidence/(precision+shrink),-.7,.7)
            measure=metrics(p,y,z+delta)-base
            info={'prior':shrink,'all':measure.mean(0).tolist()}
            for k,mask in [('new',cold),('wide_new',cold&(w>40)),('short_new',cold&(w<=10)),('medium_new',cold&(w<=40)&(w>10)),
                           ('evening_new',cold&(ctx[:,2]%86400>=17*3600))]:
                info[k]=change(ctx[mask,1],measure[mask,0])
            print(name,shrink,*(round(info[k]['delta'],6) for k in ['new','wide_new','short_new','medium_new','evening_new']),flush=True)
            result.append(info)
        out[name]=result
    # Keep only aggregate diagnostics. The per-occurrence residuals must not enter inference.
    (V34/'training_diagnostic.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':study()
