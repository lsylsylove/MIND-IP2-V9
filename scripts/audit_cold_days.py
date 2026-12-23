"""Measure chronological transfer when the majority of a slate contains new IDs."""
import argparse
import json
from pathlib import Path
import numpy as np

from cache_mind import OUT
from compare_transfer import change
from pair_route import margins


def read_scores(run,ctx):
    cfg=json.loads((run/'config.json').read_text())
    if cfg['last_day']!=11 or cfg['ip2']:
        raise ValueError('Expected day 11 cutoff without supervised IP2')
    with np.load(run/'transfer_rows.npz') as f:
        ix=f['ctx'][:,2]//86400<15
        keep=f['ctx'][ix]
        order=np.argsort(keep[:,0])
        if not np.array_equal(keep[order],ctx):
            raise ValueError('Evaluation impression order mismatch')
        return f['auc'][ix][order].astype('d')


def prepare(cache,interest):
    def load(key):
        return np.load(cache/'train'/f'{key}.npy',mmap_mode='r')
    ctx,ptr,c=load('ctx'),load('ptr'),load('cand')
    width=np.diff(ptr)
    training=ctx[:,2]//86400<=11
    seen=np.bincount(c[np.repeat(training,width)],minlength=int(c.max())+1)>0
    overlap=np.add.reduceat(seen[c],ptr[:-1],dtype=np.int32)
    cold=overlap*2<width
    # Keep exposure availability distinct from whether labels were seen.
    rows=np.flatnonzero(~training)
    rows=rows[np.argsort(ctx[rows,0])]
    pair_rows=rows[width[rows]==2]
    with np.load(interest/'data.npz') as d:
        times=d['ctx'][:,2]
        valid=(times//86400>11)&(times//86400<15)
        ix=np.flatnonzero(valid)
        ix=ix[np.argsort(d['ctx'][ix,0])]
        if not np.array_equal(ctx[pair_rows],d['ctx'][ix]):
            raise ValueError('Mismatched pair IDs')
        pref=margins(times,d['c'],d['x'],d['names'].tolist())[ix]
        correct=pref*(2*d['y'][ix]-1)>0
    forced=np.full(len(rows),np.nan)
    forced[width[rows]==2]=np.where(pref!=0,correct,np.nan)
    return ctx[rows,:3],cold[rows],forced


def audit(cache,base,runs,out):
    ctx,cold,forced=prepare(cache,base.parent/'pair_interest')
    day=ctx[:,2]//86400
    def routed(run):
        score=read_scores(run,ctx)
        return np.where(np.isfinite(forced),forced,score)
    old=routed(base)
    results={}
    for run in runs:
        score=routed(run)
        stats={}
        for label,ix in [('day12',day==12),('day13',day==13),('day14',day==14),
                         ('late',day>=13),('late_cold',(day>=13)&cold)]:
            stats[label]=dict(baseline=old[ix].mean(),candidate=score[ix].mean(),
                              majority_unseen_share=cold[ix].mean(),
                              **change(ctx[ix,1],score[ix]-old[ix]))
        results[run.name]=stats
        result=stats['late_cold']
        print(run.name,'delta',round(result['delta'],6),'interval',np.round(result['ci95'],6),
              'n',result['impressions'],flush=True)
    out.write_text(json.dumps(dict(baseline=base.name,comparisons=results),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('baseline',type=Path)
    p.add_argument('runs',type=Path,nargs='+')
    p.add_argument('--cache',type=Path,default=OUT)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    audit(a.cache,a.baseline,a.runs,a.out)
