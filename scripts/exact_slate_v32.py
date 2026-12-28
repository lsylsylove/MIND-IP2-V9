"""Diagnose how much exact, earlier-slate evidence exists beyond two items."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.pair_review_v29 import support, load, ROOT
V32=ROOT.parent/'v32'

def frames(splits):
    data=[]
    for split in splits:
        ptr=load(split,'ptr')
        w=np.diff(ptr)
        ix=np.flatnonzero((w>=3)&(w<=10))
        ctx=load(split,'ctx')[ix]
        off=ptr[ix,None]+np.arange(10)
        valid=off<ptr[ix+1,None]
        pos=np.where(valid,off,0)
        raw=load(split,'cand')[pos]
        value=np.where(valid,raw,2**30)
        order=np.argsort(value,axis=1)
        ids=np.take_along_axis(value,order,1)
        at=np.take_along_axis(pos,order,1)
        data.append((ctx,w[ix],ids,at,ix))
    ctx,w,ids,pos,ix=map(np.concatenate,zip(*data))
    _,key=np.unique(ids,axis=0,return_inverse=True)
    n=support(key,ctx[:,2])
    return ctx,w,key,n,ids,pos,ix

def run():
    ctx,w,key,n,ids,pos,ix=frames(['train','test','official_test'])
    days=ctx[:,2]//86400
    out={}
    for split,mask in [('train12_14',(days>=12)&(days<=14)),('dev',days==15),('hidden',days>15)]:
        result={}
        for k in range(3,11):
            sel=n[mask&(w==k)]
            result[k]=[int((sel>=v).sum()) for v in (0,1,10,50,200)]
        out[split]=result
        print(split,result,flush=True)
    V32.mkdir(exist_ok=True)
    (V32/'counts.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
