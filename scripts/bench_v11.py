"""Compare V11 score adjustments with released V10 on two disjoint labeled periods."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.collaborative_v11 import V10,V11,CACHE,load,digest
from scripts.bench_v10 import Score,change
from scripts.metrics_v10 import metrics
from scripts.select_v10 import restore,frame,infer,correction

class Eval:
    def __init__(self,day):
        if day not in (14,15):raise ValueError(day)
        self.day=day
        self.split='train' if day==14 else 'test'
        cfg=json.loads((V10/'selection.json').read_text())
        if day==14:
            import torch
            torch.cuda.set_per_process_memory_fraction(.13)
            torch.set_float32_matmul_precision('highest')
            b=Score(True)
            self.ix=np.flatnonzero(b.valid)
            a=frame(14,'train',self.ix,b.w,b.ctx[:,3])
            assert cfg['gate']==0
            cond=infer(restore('conditional'),a)
            self.z=b.base+correction(0,a[:,0].astype('f'),cond,np.repeat(b.cold,b.w),cfg)
            self.p,self.y,self.cold,self.ctx=b.p,b.y,b.cold,b.ctx
            self.val=b.late
        else:
            from scripts.select_v10 import cold_rows
            self.p,self.y,self.ctx,c=[load('test',k) for k in ('ptr','labels','ctx','cand')]
            self.cold=cold_rows(c,self.p,15)
            self.z=np.load(V10/'recheck/scores.npy')
            self.val=np.ones(len(self.ctx),bool)
            width=np.diff(self.p)
            self.ix=np.flatnonzero(np.repeat(width>2,width))
        self.w=np.diff(self.p)
        self.mask=np.repeat(self.val,self.w)
        self.sub=self.mask if day==14 else self.mask[self.ix]
        self.rows=np.flatnonzero(np.diff(load(self.split,'ptr'))>2)
        if day==14:self.rows=self.rows[load('train','ctx')[self.rows,2]//86400==14]
        self.loc=np.flatnonzero(np.repeat(self.w>2,self.w)[self.mask])
        self.ptr=np.r_[0,np.cumsum(self.w[self.val])]
        self.labels=self.y[self.mask]
        self.base=self.z[self.mask]
        self.ref=metrics(self.ptr,self.labels,self.base)
        want=cfg['day14'] if day==14 else cfg
        np.testing.assert_allclose(self.ref.mean(0),[want[k] for k in ('auc','mrr','ndcg5','ndcg10')],rtol=0,atol=1.e-10)
        print('V10 reference',day,len(self.ref),self.ref.mean(0),flush=True)

    def measure(self,adjustment):
        z=self.base.copy()
        z[self.loc]+=adjustment
        m=metrics(self.ptr,self.labels,z)
        d=m[:,0]-self.ref[:,0]
        c=self.ctx[self.val]
        w=self.w[self.val]
        return dict(**dict(zip(('auc','mrr','ndcg5','ndcg10'),m.mean(0))),**change(c[:,1],d),
            cold=d[self.cold[self.val]&(w>2)].mean(),wide=d[w>40].mean(),small=d[(w>2)&(w<=10)].mean(),
            late=d[c[:,2]%86400>=17*3600].mean(),empty=d[c[:,3]==0].mean(),gains=(m-self.ref).mean(0).tolist())

def benchmark(day):
    b=Eval(day)
    x=np.load(CACHE/f'collab_{day}.npy',mmap_mode='r')[b.sub].T.copy()
    res=[]
    for j in (2,8,14,0,1,4,5,11,17):
        col=x[j].astype('f')
        sd=col.std()
        for scale in (.04,.12,-.04):
            alpha=float(scale/sd)
            r=b.measure(np.clip(alpha*col,-.55,.55))
            res.append(dict(j=j,alpha=alpha,**r))
            print(day,j,'%.4g'%alpha,*(round(r[k],7) for k in ('delta','cold','wide','late')),flush=True)
    (V11/f'benchmark_{day}.json').write_text(json.dumps(res,indent=2))

if __name__=='__main__':
    for day in (14,15):benchmark(day)
