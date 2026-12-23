"""Chronological diagnostics for the two-candidate interest rule."""
from pathlib import Path
import json
import numpy as np
from pair_interest import preceding_mean
from pair_route import margins


def all_scores(time,cand,individual,names):
    cols=[names.index(k) for k in ('semantic_center_mean','bge_center_mean','subcategory_resid')]
    x=individual[:,cols].astype('d')
    scale=x[time//86400<=11].std(axis=0).clip(min=1e-6)
    raw=(x/scale)@np.array([2.,1.,1.])
    key=cand[:,0].astype(np.int64)*1000000+cand[:,1]
    prior=preceding_mean(key,time,raw[:,None],30)[:,0]
    yield 'control',prior+.025*raw
    z=raw/np.std(raw[time//86400<=11])
    for name,signal in [
        ('clipped',np.clip(z,-2,2)),('compressed',np.arcsinh(z)),('bounded',np.tanh(z)),
        ('linear',z),('large',z*np.minimum(np.abs(z),2)),
        ('tail',np.sign(z)*np.maximum(0,np.abs(z)-.4)),
    ]:
        stats=preceding_mean(key,time,np.column_stack([signal,signal**2,np.ones_like(signal)]),30)
        avg,var,n=stats.T
        var=np.maximum(.1,var-avg**2)
        for weight in (.01,.04,.1):
            yield f'{name}_{weight}',avg+weight*z
        yield f'{name}_adaptive',avg+z*(.02+.3*(1-n))
        yield f'{name}_variance',avg+.04*var*z
        yield f'{name}_confidence',avg+z*(.01+.09*np.exp(-20*abs(avg)))


def main():
    folder=Path('outputs/rerank/pair_interest')
    with np.load(folder/'data.npz') as a:
        x,c,ctx,y,names=a['x'],a['c'],a['ctx'],a['y'],a['names'].tolist()
    t=ctx[:,2]
    day=t//86400
    scores={}
    for name,score in all_scores(t,c,x,names):
        correct=(score*(2*y-1)>0)+.5*(score==0)
        if name=='control':
            np.testing.assert_allclose(score,margins(t,c,x,names))
            base=correct
        results=[correct[day==d].mean() for d in range(12,16)]
        keep=(day>=12)&(day<=14)
        delta=correct[keep]-base[keep]
        _,groups=np.unique(c[keep],axis=0,return_inverse=True)
        sums=np.bincount(groups,weights=delta-delta.mean())
        se=np.sqrt(sums@sums)/len(delta)
        scores[name]=dict(days=results,backtest=correct[keep].mean(),
                          delta=delta.mean(),pair_cluster_se=se)
    (folder/'calibration.json').write_text(json.dumps(scores,indent=2))
    order=sorted(scores,key=lambda k:scores[k]['backtest'],reverse=True)
    for key in ['control']+order[:6]:
        row=scores[key]
        print(key,np.round(row['days'],5),round(row['backtest'],5),
              round(row['delta'],5),round(row['pair_cluster_se'],5))


if __name__=='__main__':
    main()
