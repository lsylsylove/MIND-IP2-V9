"""Local comparison of score arrays against a verified V5 release, no submission."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.residual_tree import OUT,ROOT,load
from scripts.pair_route import margins
from scripts.compare_transfer import change


def dev_scores():
    blend=json.loads((OUT.parent/'v5_selected/blend.json').read_text())
    return sum(w*np.load(Path(k)/'dev.npy') for k,w in blend.items())


def full_metrics(ptr,y,scores):
    # Positive ranks, computed in the original order to resolve exact ties.
    pos=np.flatnonzero(y)
    pp=np.searchsorted(pos,ptr)
    count=np.diff(pp)
    width=np.diff(ptr)
    if (count<=0).any() or (count>=width).any():
        raise ValueError('Invalid impression')
    idx=np.repeat(np.arange(len(width)),count)
    rank=np.zeros(len(pos),np.int32)
    limits=np.searchsorted([8,16,32,64,128,256],width[idx])
    for group in np.unique(limits):
        indices=np.flatnonzero(limits==group)
        for start in range(0,len(indices),20000):
            sl=indices[start:start+20000]
            r=idx[sl]
            col=np.arange(width[r].max())
            loc=ptr[r,None]+col
            ok=col<width[r,None]
            loc[~ok]=0
            t=pos[sl,None]
            pred=scores[loc]
            ahead=(pred>scores[t])|((pred==scores[t])&(loc<t))
            rank[sl]=1+(ahead & ok).sum(1)
    def total(a):
        return np.add.reduceat(a,pp[:-1])
    auc=(width*count-total(rank)-count*(count-1)/2)/(count*(width-count))
    discounts=1/np.log2(rank+1.)
    ideal=np.cumsum(1/np.log2(np.arange(2,12)))
    return np.stack([auc,total(1./rank)/count,
                     *[total(discounts*(rank<=k))/ideal[np.minimum(count,k)-1] for k in (5,10)]],1)


class Dev:
    def __init__(self):
        self.ptr=load('test','ptr')
        self.y=load('test','labels')
        self.ctx=load('test','ctx')
        self.width=np.diff(self.ptr)
        self.nonpair=np.repeat(self.width>2,self.width)
        ids=load('test','cand')
        seen=np.bincount(load('train','cand'),minlength=int(ids.max())+1)>0
        self.cold=2*np.add.reduceat(seen[ids],self.ptr[:-1],dtype=np.int32)<self.width
        with np.load(OUT.parent/'pair_interest/data.npz') as a:
            times=a['ctx'][:,2]
            valid=times//86400==15
            if not np.array_equal(a['ctx'][valid],self.ctx[self.width==2]):
                raise ValueError('Invalid pair order')
            margin=margins(times,a['c'],a['x'],a['names'].tolist())[valid]
            self.pair=a['pos'][valid][margin!=0]
            self.margin=margin[margin!=0]
            if not np.array_equal(load('test','cand')[self.pair],a['c'][valid][margin!=0]):
                raise ValueError('Mismatched candidate positions')
        self.base=dev_scores()
        self.reference=self.metrics(self.base)
        target=json.loads((OUT.parent/'v5_selected/recheck/report.json').read_text())['dev']
        expected=[target[k] for k in ['auc','mrr','ndcg5','ndcg10']]
        np.testing.assert_allclose(self.reference.mean(0),expected,rtol=0,atol=1e-10)

    def metrics(self,scores):
        scores=scores.copy()
        scores[self.pair[:,0]]=self.margin
        scores[self.pair[:,1]]=-self.margin
        if not np.isfinite(scores).all() or len(scores)!=len(self.y):
            raise ValueError('Invalid predictions')
        return full_metrics(self.ptr,self.y,scores)

    def compare(self,scores):
        result=self.metrics(scores)
        diff=result[:,0]-self.reference[:,0]
        late=self.ctx[:,2]%86400>=17*3600
        return dict(zip(['auc','mrr','ndcg5','ndcg10'],result.mean(0)),**change(self.ctx[:,1],diff),
                    late_delta=diff[late].mean(),early_delta=diff[~late].mean(),
                    empty_delta=diff[self.ctx[:,3]==0].mean(),
                    cold_delta=diff[self.cold].mean(),cold_rows=int(self.cold.sum()))


def run(run,weights,out,new):
    d=Dev()
    delta=np.load(run/'dev_delta.npy')
    stats={}
    print('V5',d.reference.mean(0),flush=True)
    for path in ([None]+new):
        name=path.name if path else 'v5'
        current=np.load(path/'dev.npy') if path else d.base
        for fraction,alpha in weights:
            if not path and fraction: continue
            scores=d.base*(1-fraction)+current*fraction
            scores[d.nonpair]+=alpha*delta
            info=d.compare(scores)
            print(name,fraction,alpha,info,flush=True)
            stats[f'{name}_{fraction}_{alpha}']=info
    out.write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('--weights',type=json.loads,default=[[0,.5],[0,.75],[0,1.]])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--new',type=Path,nargs='*',default=[])
    run(**vars(p.parse_args()))
