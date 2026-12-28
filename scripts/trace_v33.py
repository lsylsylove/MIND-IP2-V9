"""Measure the predictive value of returns beyond the first one on training data."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.residual_tree import load,ROOT
from scripts.predict_v10 import indices
from scripts.stage_submission import digest
V33=ROOT.parent/'v33'
STORE=Path('/opt/mind-ip2-storage/cache_v33')
def previous(ctx):
    uid,t=ctx[:,1],ctx[:,2]
    order=np.lexsort((t,uid))
    a,b=order[:-1],order[1:]
    tied=(uid[a]==uid[b])&(t[a]==t[b])
    unique=np.ones(len(ctx),bool)
    unique[a[tied]]=unique[b[tied]]=False
    good=unique[a]&unique[b]&(uid[a]==uid[b])&(t[a]<t[b])
    prev=np.full(len(ctx),-1,np.int32)
    prev[b[good]]=a[good]
    return prev
def returned(p,c,first,last):
    w=np.diff(p)
    a,b=indices(p,first),indices(p,last)
    # The compound keys refer to local pairs of visits, independent of input row ordering.
    k=np.repeat(np.arange(len(first),dtype='int64'),w[first])*1000000+c[a]
    j=np.repeat(np.arange(len(last),dtype='int64'),w[last])*1000000+c[b]
    j.sort()
    return a, j[np.searchsorted(j,k).clip(max=len(j)-1)]==k

def report():
    ctx,p,c,y=[load('train',k) for k in ('ctx','ptr','cand','labels')]
    prev=previous(ctx)
    w=np.diff(p)
    t=ctx[:,2]
    keep=(t//86400>=12)&(w>2)
    end=np.arange(len(ctx))
    past=end.copy()
    out=[]
    for k in range(1,6):
        past=np.where(past>=0,prev[past],-1)
        mask=(past>=0)&keep[past]&(t-t[past]<=21600)&(w>=3)
        dst=end[mask]
        src=past[dst]
        ix,ret=returned(p,c,src,dst)
        gap=np.repeat(t[dst]-t[src],w[src])
        start=np.r_[0,w[src].cumsum()[:-1]]
        seen=np.repeat(np.add.reduceat(ret,start),w[src])
        overlap=(seen-ret)/(np.repeat(w[src],w[src])-1)
        if k==2:
            _,first=returned(p,c,src,prev[dst])
            assert len(first)==len(ret)
        for lo,hi in ((0,5400),(5400,21600)):
            valid=(gap>lo)&(gap<=hi)
            part=valid&(overlap>=.4)
            def summarize(m):
                return [int(m.sum()),round(y[ix[m]].mean(),5) if m.any() else None]
            v=dict(visit=k,lo=lo,rows=int(((t[dst]-t[src]>lo)&(t[dst]-t[src]<=hi)).sum()),all=summarize(valid),yes=summarize(part&ret),no=summarize(part&~ret))
            if k==2:
                v.update({f'pattern_{x}{z}':summarize(part&(first==x)&(ret==z)) for x in (0,1) for z in (0,1)})
            out.append(v)
            print(v,flush=True)
    (V33/'trace.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':report()
