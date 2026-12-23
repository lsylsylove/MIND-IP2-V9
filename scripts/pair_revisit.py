"""Infer pair preferences from completed, strictly earlier revisits only."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.pair_route import margins, pair_rows
from scripts.pair_interest import affinities
from scripts.residual_tree import OUT,ROOT,load
from scripts.transition_features import pairs


def completed_evidence(time,keys,sign,queries,qkeys):
    """Join cumulative return evidence to later queries, excluding all ties."""
    time=np.asarray(time,dtype=np.int64)
    keys=np.asarray(keys,dtype=np.int64)
    if not len(time):
        return np.zeros(len(queries)),np.zeros(len(queries),int)
    stride=1+max(int(time.max()),int(queries.max()))
    code=keys*stride+time
    order=np.argsort(code,kind='stable')
    prior=code[order]
    low=np.searchsorted(prior,qkeys*stride)
    high=np.searchsorted(prior,qkeys*stride+queries)
    sums=np.r_[0.,np.cumsum(sign[order],dtype='d')]
    return sums[high]-sums[low],high-low


def signals(cache,splits):
    def cat(k):
        return np.concatenate([load(s,k,cache) for s in splits])
    ctx=cat('ctx')
    w=np.concatenate([np.diff(load(s,'ptr',cache)) for s in splits])
    p=np.r_[0,w.cumsum()]
    c=cat('cand')
    prev,off=pairs(ctx,p)
    dst=np.flatnonzero(np.diff(off)==2)
    src=prev[dst]
    # Sort article IDs solely to establish a common orientation, never for scoring.
    pair=c[p[src,None]+np.arange(2)]
    pair.sort(axis=1)
    widths=w[dst]
    at=np.repeat(p[dst]-np.r_[0,widths.cumsum()[:-1]],widths)+np.arange(widths.sum())
    shown=c[at]
    def found(column):
        return np.logical_or.reduceat(shown==np.repeat(pair[:,column],widths),np.r_[0,widths.cumsum()[:-1]])
    a,b=found(0),found(1)
    use=a^b
    target=np.flatnonzero(w==2)
    pos=p[target,None]+np.arange(2)
    pos=np.take_along_axis(pos,c[pos].argsort(axis=1),axis=1)
    cand=c[pos]
    querykey=cand[:,0].astype('int64')*1000000+cand[:,1]
    key=pair[:,0].astype('int64')*1000000+pair[:,1]
    # If only B remains, A has positive evidence.
    sign=b.astype(int)-a.astype(int)
    times=ctx[target,2]
    lag=ctx[dst,2]-ctx[src,2]
    evidence=[]
    for limit in [5400,1800,600]:
        ix=use&(lag<=limit)
        evidence.append(completed_evidence(ctx[dst[ix],2],key[ix],sign[ix],times,querykey))
    return times,cand,evidence


def combine(margin,total,count,prior=5.,individual=None,weight=.0):
    if prior<=0:
        raise ValueError('Positive prior required')
    # Keep the original prediction for pairs with no completed return.
    scale=np.clip(margin,-1.5,1.5)
    score=(total+prior*scale)/(count+prior)
    if individual is not None:
        score+=weight*individual
    return np.where(count>0,score,margin)


def route_values(cache,split,device='cpu'):
    """Compute scores from unlabeled candidates, times and pre-period histories."""
    splits=['train','test']+(['official_test'] if split=='official_test' else [])
    t,c,evidence=signals(cache,splits)
    parts=[pair_rows(cache,s) for s in splits]
    times,h,cand,positions=map(np.concatenate,zip(*parts))
    if not np.array_equal(t,times) or not np.array_equal(c,cand):
        raise ValueError('Pair position mismatch')
    x,names=affinities(cache,h,c,device)
    raw=margins(t,c,x,names)
    total,count=evidence[1]  # 30-minute returns
    combined=combine(raw,total,count,10.)
    dest=slice(len(t)-len(parts[-1][0]),None)
    return positions[dest],raw[dest],combined[dest],count[dest]


def store_pair(cache,split,out):
    pos,raw,score,count=route_values(cache,split)
    if not np.isfinite(score).all():
        raise ValueError('Nonfinite pair score')
    if split=='test':
        with np.load(cache.parent/'pair_interest/data.npz') as d:
            t=d['ctx'][:,2]
            ref=margins(t,d['c'],d['x'],d['names'].tolist())[t//86400==15]
            assert np.array_equal(np.sign(ref),np.sign(raw))
    np.savez(out,pos=pos,raw=raw,score=score,count=count)
    print(split,len(pos),'with past returns',int((count>0).sum()),'changed',int((np.sign(score)!=np.sign(raw)).sum()),flush=True)


def study(cache,out):
    with np.load(cache.parent/'pair_interest/data.npz') as a:
        ctx,c,x,y,names=a['ctx'],a['c'],a['x'],a['y'],a['names'].tolist()
    t,cand,evidence=signals(cache,['train','test'])
    assert np.array_equal(c,cand) and np.array_equal(ctx[:,2],t)
    m=margins(t,c,x,names)
    days=t//86400
    result={}
    for i,limit in enumerate([5400,1800,600]):
        total,count=evidence[i]
        for strength in [0,1,3,10,30,100]:
            score=m if strength==0 else combine(m,total,count,strength)
            acc=(score*(2*y-1)>0)+.5*(score==0)
            stats={}
            for day in [12,13,14,15]:
                keep=days==day
                stats[str(day)]=dict(auc=float(acc[keep].mean()),covered=float((count[keep]>0).mean()))
            stats['backtest']=float(acc[(days>=12)&(days<=14)].mean())
            print(limit,strength,round(stats['backtest'],5),[round(stats[str(k)]['auc'],5) for k in range(12,16)],flush=True)
            result[f'{limit}_{strength}']=stats
    out.write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=OUT)
    p.add_argument('--out',type=Path,default=ROOT/'pair_audit.json')
    p.add_argument('--split',choices=['test','official_test'])
    args=p.parse_args()
    if args.split:
        if args.out.suffix!='.npz':
            p.error('Supply a .npz output for pair scores')
        store_pair(args.cache,args.split,args.out)
    else:
        study(args.cache,args.out)
