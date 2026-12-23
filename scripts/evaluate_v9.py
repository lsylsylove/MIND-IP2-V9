"""Matched dev and temporal comparisons, keeping the frozen V8 two-item rule."""
import json,sys,argparse
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.profiles_v9 import V9,ROOT,load
from scripts.select_v8 import SELECTED
from scripts.score_v6 import full_metrics
from scripts.residual_tree import row_auc
from scripts.compare_transfer import change


class Benchmark:
    def __init__(self,temporal):
        self.temporal=temporal
        self.split=s='train' if temporal else 'test'
        ptr,ctx,y,ids=[load(s,k) for k in ('ptr','ctx','labels','cand')]
        w=np.diff(ptr)
        self.rows=keep=(ctx[:,2]//86400==14)&(w>2) if temporal else np.ones(len(ctx),bool)
        self.valid=ix=np.repeat(keep,w)
        self.ctx=ctx[keep]
        self.w=w[keep]
        self.p=np.r_[0,self.w.cumsum()]
        self.y=y[ix]
        self.multi=np.repeat(self.w>2,self.w)
        if temporal:
            data=ROOT.parent/'v8'
            self.base=np.load(ROOT/'early.npy')[ix]
            previous=np.load(ROOT.parent/'v7_return_calibration/learned/train_delta.npy')
            nn=np.load(data/'temporal12/delta.npy')
            tree=np.load(data/'trees12/delta.npy')
            self.base+=.25*previous+(.8/.7)*(.25*nn+.5*tree)
        else:self.base=np.load(SELECTED/'recheck/scores.npy')
        self.old=row_auc(self.p,self.y,self.base)
        np.testing.assert_allclose(self.old.mean(),.770120823530024+.0009620575298104894 if temporal else .8011472606423115,rtol=0,atol=1e-10)
        train=load('train','ctx')[:,2]//86400<=(12 if temporal else 14)
        a=load('train','cand')[np.repeat(train,np.diff(load('train','ptr')))]
        seen=np.bincount(a,minlength=int(ids.max())+1)>0
        self.cold=np.add.reduceat(seen[ids[ix]],self.p[:-1],dtype=np.int32)*2<self.w
        self.late=self.ctx[:,2]%86400>=17*3600
        print('V8',s,self.old.mean(),'cold',self.cold.sum(),flush=True)

    def measure(self,z,all_metrics=False):
        if not np.isfinite(z).all():raise ValueError('Nonfinite predictions')
        if all_metrics:
            m=full_metrics(self.p,self.y,z)
            new=m[:,0]
        else:new=row_auc(self.p,self.y,z)
        d=new-self.old
        info=dict(auc=new.mean(),**change(self.ctx[:,1],d),cold=d[self.cold].mean(),
            late=d[self.late].mean(),wide=d[self.w>40].mean(),empty=d[self.ctx[:,3]==0].mean(),
            known=d[self.ctx[:,3]>=5].mean(),small=d[self.w<=10].mean())
        if all_metrics:info.update(dict(zip(['mrr','ndcg5','ndcg10'],m.mean(0)[1:])))
        return info

def audit(temporal):
    b=Benchmark(temporal)
    x=np.load(V9/f'response_{b.split}.npy',mmap_mode='r')[b.valid].T.copy()
    reports=[]
    for j in range(len(x)):
        # Keep increments small and comparable across different scales.
        col=x[j].astype('f')
        col[~b.multi]=0
        sd=col.std()
        for alpha in [.04,-.04]:
            value=np.float32(alpha/sd)
            result=b.measure(b.base+value*col)
            print(j,round(float(value),4),*(round(result[k],7) for k in ['delta','cold','late','wide']),flush=True)
            reports.append(dict(column=j,scale=float(value),**result))
    (V9/f'personal_{b.split}.json').write_text(json.dumps(reports,indent=2))

def fusion(names):
    b=Benchmark(False)
    for name in names:
        path=V9/name
        values=np.load(path/'dev.npy')
        reports=[]
        for alpha in [.25,.5,.75,1.]:
            z=b.base.copy()
            z[b.multi]+=alpha*(values[b.multi]-z[b.multi])
            report=b.measure(z,True)
            print(name,alpha,report,flush=True)
            reports.append(dict(alpha=alpha,**report))
        (path/'blend.json').write_text(json.dumps(reports,indent=2))

if __name__=='__main__':
    if len(sys.argv)>1:fusion(sys.argv[1:])
    else:
        audit(True)
        audit(False)
