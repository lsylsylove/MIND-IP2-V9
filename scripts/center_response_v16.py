"""Audit popularity-centered co-display effects, with a stronger late control."""
import json,sys,ctypes,tempfile,subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.rank_pairs_v16 import reference,V15,V16,load,measure,unrefreshed,digest

def center(ctx,p,c,raw):
    if (len(ctx)+1!=len(p) or p[0] or p[-1]!=len(c) or (np.diff(p)<=0).any() or c.min()<0
        or raw.shape!=(len(c),4) or not np.isfinite(raw).all() or np.ptp(ctx[:,2]//86400)!=0):
        raise ValueError('Misaligned inputs or crossed daily boundary')
    out=np.zeros((len(c),8),'f')
    t=ctx[:,2]
    args=[np.ascontiguousarray(a,dtype=d) for a,d in zip([t.argsort(kind='stable'),t,p,c,raw],['i','i','i8','i','f'])]+[out]
    with tempfile.TemporaryDirectory() as tmp:
        so=Path(tmp)/'center.so'
        subprocess.run(['g++','-O3','-std=c++17','-march=native','-fPIC','-shared','src/center_response_v16.cpp','-o',str(so)],check=True)
        f=ctypes.CDLL(str(so)).center
        f.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*len(args)
        f.restype=None
        f(len(ctx),int(c.max())+1,*(a.ctypes.data for a in args))
    assert np.isfinite(out).all()
    return out

def variants(raw,centered,w,cold):
    # Compare item centering with width-conditioned centering and a conservative warm fallback.
    for j in (1,2,3,5,6,7):
        yield .4*centered[:,j]
    use=np.repeat((w<=40)|cold,w)
    yield np.where(use,.4*raw[:,1],0.)
    yield np.where(use,.15*raw[:,2],0.)
    for j in (1,5):
        yield np.where(use,.4*raw[:,1],.4*centered[:,j])
    yield np.where(np.repeat(cold,w),.4*raw[:,3],np.where(use,.4*raw[:,1],0.))

def delayed(ctx,w,d):
    from scripts.bench_v13 import reference as earlier
    b=earlier(14)
    z=b.base+.25*np.load(V15.parent/'v14/net_delta14.npy')[b.mask]+d[b.mask]
    np.testing.assert_array_equal(ctx,b.ctx)
    np.testing.assert_array_equal(w,b.w)
    np.save(V16/'late.npy',z)
    return z,b.val,b.mask

def check():
    res={}
    for day in (14,15):
        ctx,p,y,w,cold,base,d=reference(day)
        split='train' if day==14 else 'test'
        c=load(split,'cand')
        if day==14:
            widths=np.diff(load(split,'ptr'))
            c=c[np.repeat((load(split,'ctx')[:,2]//86400==day)&(widths>2),widths)]
        raw=np.load(V16/f'pred_{day}.npy',mmap_mode='r')
        a=center(ctx,p,c,raw)
        np.save(V16/f'center_{day}.npy',a)
        preds=list(variants(raw,a,w,cold))
        res[str(day)]=measure(str(day),ctx,p,y,w,cold,base,preds)
        if day==15:
            res['original']=measure('original',ctx,p,y,w,cold,unrefreshed(w,cold)+d,preds)
        else:
            z,val,mask=delayed(ctx,w,d)
            res['late']=measure('late',ctx[val],np.r_[0,w[val].cumsum()],y[mask],w[val],cold[val],z,[x[mask] for x in preds])
    (V16/'center.json').write_text(json.dumps(res,indent=2))
    eligible=[]
    for i in range(len(preds)):
        rows=[res[t][i] for t in ['14','15','original']]
        if (min(min(r['gains']+[r['all']['ci95'][0],r['cold']['delta']]) for r in rows)>0
            and min(r['wide']['delta'] for r in rows)>=0 and res['late'][i]['all']['delta']>0
            and res['14'][i]['coldwide']['ci95'][0]>0):
            eligible.append(i)
    print('Eligible',eligible)
    if eligible:
        best=max(eligible,key=lambda i:min(res[t][i]['all']['ci95'][0] for t in ['14','15','original']))
        keys=[V16/'pairs.pt',V16/'center.json',V15.parent/'v15_selected/selection.json',Path(__file__),
              Path('src/paired_response_v16.cpp'),Path('scripts/paired_response_v16.py'),Path('src/center_response_v16.cpp'),
              Path('scripts/rank_pairs_v16.py')]
        (V16/'choice.json').write_text(json.dumps(dict(index=best,dev=res['15'][best]['scores'],sha={str(k):digest(k) for k in keys}),indent=2))
        print('Selected',best,res['15'][best]['scores'])
if __name__=='__main__':check()
