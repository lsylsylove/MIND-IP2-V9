"""Partial replacement of the reader component at fixed list evidence, with matched late checks."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.review_v22 import get,load,change,R,V22,metrics
from scripts.route_offset_v21 import variants,baseline,cold14,measure
from scripts.select_joint_v22 import reference as time_ref,select,digest
from scripts.bench_v13 import reference
V24=R/'v24'

def configurations():
    for scope in ['all','wide']:
        for amount,drop in [(.12,0.),(.2,0.),(.2,.4),(.25,.7),(.35,1.)]:
            for shrink in ([0.,.5] if drop else [0.]):
                yield dict(scope=scope,amount=amount,drop=drop,shrink=shrink)

def apply(reader,people,cond,w,cfg):
    a=cfg['amount']*reader-cfg['drop']*people-cfg['shrink']*cond
    if cfg['scope']=='wide':a=np.where(np.repeat(w>40,w),a,0.)
    return a

def late_inputs():
    b=reference(14)
    ctx,p,y,w,legacy,_,_,u=baseline(14)
    np.testing.assert_array_equal(ctx,b.ctx)
    rows,cold=cold14()
    raw=np.load(R/'v21/pred_14.npy',mmap_mode='r')
    inc=list(variants(raw,w,cold))[3]
    z=np.load(R/'v16/late.npy')+u[b.mask]+inc[b.mask]
    target=json.loads((V22/'matched_late.json').read_text())['v21']
    np.testing.assert_allclose(metrics(b.ptr,b.labels,z).mean(0),target,rtol=0,atol=1.e-10)
    direct,known,_=np.load(V22/'fixed_14.npy',mmap_mode='r')[b.mask].T
    hist=np.load(R/'v12/temporal_delta.npy')
    people=b.base-(b.z[b.mask]+hist)+.15*known
    from scripts.bench_v10 import Score
    cond=b.z[b.mask]-Score(True).base[b.mask]-direct
    reader=np.load(V22/'pred_14.npy',mmap_mode='r')[b.mask,0]
    width=w[b.val]
    prior=np.load(V22/'matched_late.npy')
    np.testing.assert_allclose(z+np.where(np.repeat(width>40,width),.35*reader-people-cond,0.),prior,rtol=0,atol=2.e-6)
    np.savez(V24/'late.npz',ctx=ctx[b.val],ptr=b.ptr,y=b.labels,cold=cold[b.val],base=z,reader=reader,people=people,cond=cond)

def split_parts(split,pos):
    a,b,c=get(9,split),get(10,split),get(12,split)
    history=np.load(R/'v12/updated_history_delta.npy')[pos] if split=='test' else 0.
    if split=='test':
        direct,known,_=np.load(V22/'fixed_15.npy').T
    else:
        from scripts.fit_v9 import feedback
        known=feedback(np.load(R/'v9/known_official_test.npy',mmap_mode='r')[pos],json.loads((R/'v9/feedback.json').read_text())['coefs'])
        direct=np.clip(.24*np.load(R/'v10/replayed_official_test.npy',mmap_mode='r')[2,pos],-.6,.6)
    return c[pos]-(b[pos]+history)+.15*known,b[pos]-a[pos]-direct

def check():
    if not (V24/'late.npz').exists():late_inputs()
    res={}
    configs=list(configurations())
    with np.load(V24/'late.npz') as d:
        w=np.diff(d['ptr'])
        preds=[apply(d['reader'],d['people'],d['cond'],w,cfg) for cfg in configs]
        res['late']=measure('late',d['ctx'],d['ptr'],d['y'],w,d['cold'],d['base'],preds)
    for day in [14,15]:
        ctx,p,y,w,cold,z,_=time_ref(day)
        ids=np.flatnonzero(np.repeat(w>2,w))
        reader=np.load(V22/f'pred_{day}.npy',mmap_mode='r')[:,0]
        people,cond=split_parts('test',ids) if day==15 else (0.,0.)
        preds=[]
        for cfg in configs:
            arr=np.zeros_like(z)
            arr[ids]=apply(reader,people,cond,w[w>2],cfg)
            preds.append(arr)
        res[str(day)]=measure(str(day),ctx,p,y,w,cold,z,preds)
        if day==15:
            hist=np.load(R/'v12/updated_history_delta.npy')
            res['original']=measure('original',ctx,p,y,w,cold,z-hist,preds)
    (V24/'grid.json').write_text(json.dumps(res,indent=2))
    i=select(res)
    if i is not None:
        keys=[V24/'grid.json',V22/'joint.pt',R/'v21_selected/selection.json',Path(__file__),Path('scripts/unify_v22.py'),Path('scripts/evidence_v22.py')]
        choice=dict(index=i,cfg=configs[i],dev=res['15'][i]['scores'],sha={str(k):digest(k) for k in keys})
        (V24/'choice.json').write_text(json.dumps(choice,indent=2))
        print('Selected',i,choice['cfg'],choice['dev'])
if __name__=='__main__':check()
