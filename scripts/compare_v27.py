"""Evaluate a frozen correction against V26 under matched ranking conditions."""
from pathlib import Path
import sys, json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.check_v26 import V26, reference, refresh, latebase, measure, R, digest
from scripts.review_v22 import get, metrics, change
from scripts.style_v27 import V27

SCALES = (.25,.50,.85)

def control(day):
    ctx,p,y,w,cold,z = reference(day)
    local = .75*np.load(V26/f'pred_{day}.npy',mmap_mode='r')[:,2]
    if day==14:
        z = refresh(z)+local+np.load(V26/'shifted_v10_delta.npy')
        matched = json.loads((V26/'bridge.json').read_text())['combined']['proxy']
    else:
        z[np.repeat(w>2,w)]+=local
        np.testing.assert_array_equal(z,get(26))
        matched = json.loads((V26/'choice.json').read_text())['dev']
    np.testing.assert_allclose(metrics(p,y,z).mean(0),matched,rtol=0,atol=1.e-10)
    return ctx,p,y,w,cold,z

def grid(root,cols,scales):
    res={}
    for day in (14,15):
        ctx,p,y,w,cold,z=control(day)
        data=np.load(root/f'pred_{day}.npy',mmap_mode='r')
        assert data.shape==(int(w[w>2].sum()),cols) and np.isfinite(data).all()
        updates=[]
        use=np.repeat(w>2,w)
        for r in data.T:
            for alpha in scales:
                d=np.zeros_like(z)
                d[use]=alpha*r
                updates.append(d)
        res[str(day)]=measure(str(day),ctx,p,y,w,cold,z,updates)
        if day==14:
            late=ctx[:,2]%86400>=17*3600
            keep=np.repeat(late,w)
            late0=latebase()+.75*np.load(V26/'pred_14.npy',mmap_mode='r')[keep,2]
            args=(ctx[late],np.r_[0,w[late].cumsum()],y[keep],w[late],cold[late])
            res['late']=measure('late',*args,late0,[d[keep] for d in updates])
            res['next_evening']=measure('next_evening',*args,z[keep],[d[keep] for d in updates])
        else:
            res['original']=measure('original',ctx,p,y,w,cold,z-np.load(R/'v12/updated_history_delta.npy'),updates)
        del updates,data,z
    (root/'grid.json').write_text(json.dumps(res,indent=2))
    return res

def select(res):
    valid = []
    for i,k in enumerate(res['14']):
        checks = [res[t][i] for t in ['14','15','original']]
        if (min(min(a['gains']+[a['all']['ci95'][0],a['cold']['delta'],a['wide']['delta']]) for a in checks)>0
            and k['coldwide']['ci95'][0]>0
            and min(res[t][i]['all']['delta'] for t in ('late','next_evening'))>0):
            valid.append(i)
    print('Eligible', valid,flush=True)
    if not valid:return None
    return max(valid,key=lambda i:min(res[t][i]['all']['ci95'][0] for t in ('14','15','original')))

def run():
    res=grid(V27,6,SCALES)
    j=select(res)
    if j is not None:
        keys=[V27/'model.pt',V27/'grid.json',V26/'choice.json',Path('scripts/fit_style_v27.py'),
              Path('scripts/style_v27.py'),Path(__file__)]
        cfg=dict(index=j,column=j//len(SCALES),alpha=SCALES[j%len(SCALES)],dev=res['15'][j]['scores'],
                 sha={str(k):digest(k) for k in keys})
        (V27/'choice.json').write_text(json.dumps(cfg,indent=2))
        print('Selected',j,cfg['dev'],flush=True)

if __name__=='__main__':
    run()
