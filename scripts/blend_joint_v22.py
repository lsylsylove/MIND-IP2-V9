"""Partial replacement to retain useful evidence from earlier readers."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.select_joint_v22 import V22,V21,reference,select,measure,R,digest

def variants(raw,old,w):
    assert len(raw)==len(old)==w.sum()
    for reader in (raw[:,0],.5*(raw[:,0]+raw[:,2])):
        for alpha in (.25,.4):
            for fraction in (.4,.7):
                yield fraction*(alpha*reader-old)
    for lo in (10,40):
        long=np.repeat(w>lo,w)
        for fraction in (.5,1.):
            yield np.where(long,fraction*(.35*raw[:,0]-old),0.)

def check():
    res={}
    for day in (14,15):
        ctx,p,y,w,cold,z,old=reference(day)
        mask=np.repeat(w>2,w)
        a=np.load(V22/f'pred_{day}.npy',mmap_mode='r')
        preds=[]
        for raw in variants(a,old[mask],w[w>2]):
            val=np.zeros_like(z)
            val[mask]=raw
            preds.append(val)
        res[str(day)]=measure(str(day),ctx,p,y,w,cold,z,preds)
        if day==14:
            late=ctx[:,2]%86400>=17*3600
            sub=np.repeat(late,w)
            res['late']=measure('late',ctx[late],np.r_[0,w[late].cumsum()],y[sub],w[late],cold[late],z[sub],[v[sub] for v in preds])
        else:
            res['original']=measure('original',ctx,p,y,w,cold,z-np.load(R/'v12/updated_history_delta.npy'),preds)
    (V22/'blend.json').write_text(json.dumps(res,indent=2))
    j=select(res)
    if j is not None:
        keys=[V22/'blend.json',V22/'joint.pt',V21.parent/'v21_selected/selection.json',Path(__file__),Path('scripts/select_joint_v22.py'),Path('scripts/unify_v22.py'),Path('scripts/evidence_v22.py')]
        choice=dict(index=j,dev=res['15'][j]['scores'],sha={str(k):digest(k) for k in keys})
        (V22/'blend_choice.json').write_text(json.dumps(choice,indent=2))
        print('Selected',j,choice['dev'])
if __name__=='__main__':check()
