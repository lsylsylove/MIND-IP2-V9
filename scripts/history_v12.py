"""Diagnose incremental value of fresh, already-visible clicks vs. previous training records."""
import sys,json
from pathlib import Path
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.select_v11 import V11,SELECTED,CACHE,SEEDS,load,digest,adjustment
from scripts.bench_v11 import Eval
from scripts.residual_tree import OUT
from scripts.metrics_v10 import metrics
V12=V11.parent/'v12'
V9=V11.parent/'v9'

def baseline(day):
    b=Eval(day)
    if day==14:
        cold=np.repeat(b.cold[b.val],b.w[b.val])
        cfg=json.loads((SELECTED/'selection.json').read_text())
        pred=sum(np.load(V11/f'net{s}/late.npy') for s in SEEDS)/len(SEEDS)
        b.base=b.base+adjustment(pred,cold,cfg['normal'],cfg['novel'])
    else:
        b.base=np.load(SELECTED/'recheck/scores.npy')
    b.ref=metrics(b.ptr,b.labels,b.base)
    cfg=json.loads((SELECTED/'selection.json').read_text())
    want=cfg['day14'] if day==14 else cfg
    assert abs(b.ref[:,0].mean()-want['auc'])<1.e-10
    return b

@torch.inference_mode()
def recent(split,rows,device='cuda',widths=(3,8,20)):
    if not widths or min(widths)<1 or max(widths)>100:raise ValueError('Invalid window')
    p,c,h=[load(split,k) for k in ('ptr','cand','hist')]
    vectors=torch.tensor(np.load(V9/'basis.npy'),device=device)
    meta=torch.tensor(np.load(OUT/'meta.npy')[:,:2],device=device)
    theta=torch.tensor(json.loads((V9/'feedback.json').read_text())['coefs'],device=device)
    w=np.diff(p)[rows]
    ptr=np.r_[0,w.cumsum()]
    result=np.empty((len(widths),ptr[-1]),np.float32)
    for i in range(0,len(rows),2048):
        r=rows[i:i+2048]
        sl=slice(ptr[i],ptr[i+len(r)])
        offset=np.repeat(p[r]-ptr[i:i+len(r)],w[i:i+len(r)])+np.arange(sl.start,sl.stop)
        ids=torch.tensor(c[offset],device=device,dtype=torch.long)
        hist=torch.tensor(h[r,-max(widths):],device=device,dtype=torch.long)
        row=torch.tensor(np.repeat(np.arange(len(r)),w[i:i+len(r)]),device=device)
        match=hist[row]
        valid=(match!=0)&(match!=ids[:,None])
        # Read history vectors once per row for sum scores, then gather only a bounded block for peak.
        dot=torch.empty_like(match,dtype=torch.float)
        for start in range(0,len(ids),8192):
            block=slice(start,start+8192)
            dot[block]=torch.bmm(vectors[match[block]],vectors[ids[block],:,None]).squeeze(-1)
        dot*=valid
        cat=(meta[ids,0,None]==meta[match,0])&valid
        sub=(meta[ids,1,None]==meta[match,1])&valid
        for j,k in enumerate(widths):
            peak=dot[:,-k:].amax(1).clamp_min(0)
            score=((theta[0]+theta[1])*dot[:,-k:].sum(1)
                   +(theta[2]+theta[4])*cat[:,-k:].sum(1)
                   +(theta[3]+theta[5])*sub[:,-k:].sum(1))
            score=score/(2+(match[:,-k:]!=0).sum(1)).float().sqrt()+theta[6]*peak
            result[j,sl]=score.clamp(-.8,.8).cpu().numpy()
    assert np.isfinite(result).all()
    return result

def diagnose(day):
    torch.cuda.set_per_process_memory_fraction(.13)
    torch.set_float32_matmul_precision('highest')
    b=baseline(day)
    rows=b.rows[b.val[b.w>2]]
    windows=[3,8,20]
    x=recent(b.split,rows,widths=windows)
    assert x.shape[1]==len(b.loc)
    results=[]
    for k,v in zip(windows,x):
        for scale in (-.5,-.25,.25,.5,1.):
            r=b.measure(v*scale)
            results.append(dict(window=k,scale=scale,**r))
            print(day,k,scale,*(round(r[a],7) for a in ['delta','cold','wide','late']),flush=True)
    (V12/f'history_{day}.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    for day in [14,15]:diagnose(day)
