"""Shrink corrections with limited informative observations on an article."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.select_response_v15 import combine,measure,unrefreshed,data,V14,V15,digest,load

def support(day):
    split='train' if day==14 else ('test' if day==15 else 'official_test')
    path=V14.parent/'v8/features'/f'evidence_{split}.npy'
    a=np.load(path,mmap_mode='r')
    p,ctx=[load(split,k) for k in ['ptr','ctx']]
    w=np.diff(p)
    mask=(ctx[:,2]//86400==day)&(w>2)
    ix=np.repeat(mask,w)
    support=np.expm1(a[ix,4].astype('f')*5)
    assert np.all(support>=0) and np.isfinite(support).all()
    return support

def shrink(pred,w,s,k):
    mask=np.repeat(w>2,w)
    z=pred.copy()
    z[mask]*=s/(s+k)
    return z

def check():
    res={}
    strengths=[1.,5.,20.,80.]
    for day in [15,14]:
        ctx,p,y,c,w,cold,base=data(day)
        a=np.load(V15/f'parts_{day}.npy',mmap_mode='r')
        s=support(day)
        print('Prior information',day,np.percentile(s,[10,25,50,75,90]),flush=True)
        raw=combine(a,w,3)
        preds=[shrink(raw,w,s,k) for k in strengths]
        res[str(day)]=measure(str(day),ctx,p,y,w,cold,base,preds)
        if day==15:
            res['original']=measure('original',ctx,p,y,w,cold,unrefreshed(w,cold),preds)
        else:
            from scripts.bench_v13 import reference
            b=reference(14)
            z=b.base+.25*np.load(V14/'net_delta14.npy')[b.mask]
            np.testing.assert_array_equal(ctx,b.ctx)
            res['late']=measure('late',ctx[b.val],b.ptr,b.labels,w[b.val],cold[b.val],z,[d[b.mask] for d in preds])
    (V15/'support.json').write_text(json.dumps(res,indent=2))
    options=[]
    for i in range(len(strengths)):
        rows=[res[t][i] for t in ['14','15','original']]
        if min(min(r['gains']+[r['all']['ci95'][0],r['wide']['delta'],r['cold']['delta']]) for r in rows)>0 and res['late'][i]['all']['delta']>0:
            options.append(i)
    if options:
        chosen=max(options,key=lambda i:min(res[t][i]['all']['ci95'][0] for t in ['14','15','original']))
        print('Selected',chosen,strengths[chosen])
        keys=[V15/'rank.pt',V15/'checks.json',V15/'support.json',V14.parent/'v14_selected/selection.json',Path(__file__),
              Path('src/response_v15.cpp'),Path('scripts/response_v15.py'),Path('scripts/audit_response_v15.py'),Path('scripts/select_response_v15.py')]
        (V15/'choice.json').write_text(json.dumps(dict(mode=3,index=chosen,shrink=strengths[chosen],sha={str(k):digest(k) for k in keys}),indent=2))
    else:print('No eligible candidate')
if __name__=='__main__':check()
