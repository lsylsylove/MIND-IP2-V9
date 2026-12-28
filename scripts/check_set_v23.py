"""Evaluate learned return aggregation without changing the frozen two-item route."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.select_joint_v22 import reference as earlier,V22,digest,measure,select,R,metrics
from scripts.events_v23 import V23

def control(day):
    ctx,p,y,w,cold,z,_=earlier(day)
    if day==14:
        z+=np.where(np.repeat(w>40,w),.35*np.load(V22/'pred_14.npy',mmap_mode='r')[:,0],0.)
    else:z=np.load(V22/'candidate_test.npy')
    r=json.loads((V22/'blend.json').read_text())[str(day)][11]
    np.testing.assert_allclose(metrics(p,y,z).mean(0),r['scores'],rtol=0,atol=1.e-10)
    return ctx,p,y,w,cold,z

def variants(a,w):
    for k in (0,1):
        for alpha in (.15,.35,.6):yield a[:,k]*alpha
    for alpha in (.15,.35):
        for active in (w<=10,(w>10)&(w<=40),w>40):
            yield np.where(np.repeat(active,w),a[:,0]*alpha,0.)

def evaluate():
    res={}
    for day in (14,15):
        ctx,p,y,w,cold,z=control(day)
        mask=np.repeat(w>2,w)
        a=np.load(V23/f'pred_{day}.npy')
        preds=[]
        for raw in variants(a,w[w>2]):
            val=np.zeros_like(z)
            val[mask]=raw
            preds.append(val)
        res[str(day)]=measure(str(day),ctx,p,y,w,cold,z,preds)
        if day==14:
            late=ctx[:,2]%86400>=17*3600
            sub=np.repeat(late,w)
            res['late']=measure('late',ctx[late],np.r_[0,w[late].cumsum()],y[sub],w[late],cold[late],np.load(V22/'matched_late.npy'),[v[sub] for v in preds])
        else:res['original']=measure('original',ctx,p,y,w,cold,z-np.load(R/'v12/updated_history_delta.npy'),preds)
    (V23/'grid.json').write_text(json.dumps(res,indent=2))
    j=select(res)
    if j is not None:
        print('Best',j,res['15'][j]['scores'])
        (V23/'choice.json').write_text(json.dumps(dict(index=j,dev=res['15'][j]['scores'],sha={str(k):digest(k) for k in
            (V23/'grid.json',V23/'set.pt',V22/'blend_choice.json',Path(__file__),Path('scripts/events_v23.py'),Path('scripts/set_rank_v23.py'))}),indent=2))
if __name__=='__main__':evaluate()
