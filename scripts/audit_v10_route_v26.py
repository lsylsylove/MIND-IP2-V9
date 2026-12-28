"""Sensitivity to the older V10 residual, holding every later reader model fixed."""
from pathlib import Path
import numpy as np,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.review_v22 import reroute,R,V22,metrics,change,load
from scripts.compare_v24 import V24,apply
from scripts.check_v26 import V26
from scripts.center_response_v16 import center

def analyze(label,ctx,p,c,y,z,d):
    w=np.diff(p)
    ref=metrics(p,y,z)
    mat=np.zeros((len(c),4),'f')
    mat[:,0]=d
    adj=center(ctx,p,c,mat)
    out={}
    for name,g in [('off',-d),('half',-.5*d),('article',adj[:,0]-d),('width',adj[:,4]-d)]:
        score=metrics(p,y,z+g)
        gap=score[:,0]-ref[:,0]
        out[name]=dict(all=change(ctx[:,1],gap),wide=change(ctx[w>40,1],gap[w>40]),scores=score.mean(0).tolist())
        print(label,name,'delta',round(1.e6*gap.mean()),'wide',round(1.e6*gap[w>40].mean()),flush=True)
    return out
def run():
    cfg=json.loads((V24/'choice.json').read_text())['cfg']
    result={}
    with np.load(V24/'late.npz') as d:
        ctx,p,y=d['ctx'],d['ptr'],d['y']
        w=np.diff(p)
        z=d['base']+apply(d['reader'],d['people'],d['cond'],w,cfg)
        prev,p0=[load('train',k) for k in ('ctx','ptr')]
        keep=(prev[:,2]//86400==14)&(np.diff(p0)>2)
        late=prev[keep,2]%86400>=17*3600
        np.testing.assert_array_equal(prev[keep][late],ctx)
        ix=(prev[:,2]%86400>=17*3600)&keep
        c=load('train','cand')[np.repeat(ix,np.diff(p0))]
        z+=.75*np.load(V26/'pred_14.npy',mmap_mode='r')[np.repeat(late,np.diff(p0)[keep]),2]
        np.testing.assert_allclose(metrics(p,y,z).mean(0),json.loads((V26/'grid.json').read_text())['late'][8]['scores'],rtol=0,atol=1.e-10)
        result['late']=analyze('late',ctx,p,c,y,z,d['cond'])
    ctx,p,c,y=[load('test',k) for k in ('ctx','ptr','cand','labels')]
    w=np.diff(p)
    m=np.repeat(w>2,w)
    reader=np.load(V22/'pred_15.npy',mmap_mode='r')[:,0]
    direct,known,_=np.load(V22/'fixed_15.npy',mmap_mode='r').T
    extra=.75*np.load(V26/'pred_15.npy',mmap_mode='r')[:,2]
    target=json.loads((V26/'diagnostics.json').read_text())
    for name,s in reroute():
        if name=='familiar':continue
        z=s[21].copy()
        people=s[12][m]-s[10][m]+.15*known
        cond=np.zeros_like(z)
        cond[m]=s[10][m]-s[9][m]-direct
        z[m]+=apply(reader,people,cond[m],w[w>2],cfg)
        z[m]+=extra
        np.testing.assert_allclose(metrics(p,y,z).mean(0),target[name]['v26'],rtol=0,atol=1.e-10)
        result[name]=analyze(name,ctx,p,c,y,z,cond)
    (V26/'v10_stress.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run()
