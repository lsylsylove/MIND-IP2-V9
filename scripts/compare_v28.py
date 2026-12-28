"""Test a new feature family incrementally against the selected V27 policy."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.compare_v27 import V26,V27,control,metrics,measure,latebase,digest,get,R,select
from scripts.offers_v28 import V28,CPP
SCALES=(.20,.45,.75)

def baseline(day):
    ctx,p,y,w,cold,z=control(day)
    cfg=json.loads((V27/'choice.json').read_text())
    assert (cfg['column'],cfg['alpha'])==(1,.85)
    use=np.repeat(w>2,w)
    d=.85*np.load(V27/f'pred_{day}.npy',mmap_mode='r')[:,1]
    z[use]+=d
    late=None
    if day==15:np.testing.assert_array_equal(z,get(27))
    else:
        mask=np.repeat(ctx[:,2]%86400>=17*3600,w)
        late=latebase()+.75*np.load(V26/'pred_14.npy',mmap_mode='r')[mask,2]+d[mask]
    ref=json.loads((V27/'grid.json').read_text())[str(day)][cfg['index']]['scores']
    np.testing.assert_allclose(metrics(p,y,z).mean(0),ref,atol=1e-10,rtol=0)
    return ctx,p,y,w,cold,z,late

def compare(root,scales,keys,cols=6):
    res={}
    for day in (14,15):
        ctx,p,y,w,cold,z,late0=baseline(day)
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
            args=(ctx[late],np.r_[0,w[late].cumsum()],y[keep],w[late],cold[late])
            res['late']=measure('late',*args,late0,[d[keep] for d in updates])
            res['next_evening']=measure('next_evening',*args,z[keep],[d[keep] for d in updates])
        else:
            res['original']=measure('original',ctx,p,y,w,cold,z-np.load(R/'v12/updated_history_delta.npy'),updates)
        del updates,data,z
    (root/'grid.json').write_text(json.dumps(res,indent=2))
    j=select(res)
    if j is not None:
        keys=[root/'model.pt',root/'grid.json',V27/'choice.json',Path(__file__),Path('scripts/compare_v27.py')]+keys
        cfg=dict(index=j,column=j//len(scales),alpha=scales[j%len(scales)],dev=res['15'][j]['scores'],
                 sha={str(k):digest(k) for k in keys})
        (root/'choice.json').write_text(json.dumps(cfg,indent=2))
        print('Selected',j,cfg['dev'],flush=True)
    return res
if __name__=='__main__':
    compare(V28,SCALES,[Path('scripts/fit_offers_v28.py'),Path('scripts/offers_v28.py'),CPP])
