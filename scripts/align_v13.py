"""Isolate the effect of using different frozen neural priors during replay."""
import sys,json
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.posterior_v13 import ROOT,V13,frame,blocks,restore,predict,SEEDS,digest,load
from scripts.innovation_v13 import aggregate
from scripts.residual_v13 import restore as residual, SEEDS as NETS, V12S, infer, report, cold_rows, features, metrics

def run():
    data=frame(False)
    ctx,p,c,prev,off,obs,match,neural=data
    last=ROOT.parent/'temporal_fusion_v5'
    spec=json.loads((ROOT/'early.json').read_text())
    assert digest(last/'best.pth')==spec['checkpoint_sha256']
    dev=np.load(last/'dev.npy')
    n=len(dev)
    post=np.load(V13/'posterior.npy')
    phase=ctx[:,2]//86400==15
    rows=np.flatnonzero(phase&(np.diff(p)>2))
    tmp=prev.copy()
    tmp[~phase]=-1
    x,ix,a,_,_=blocks(ctx,p,c,tmp,off,obs,match,neural,14,15)
    neural[-n:]=dev
    alt,iy,b,_,_=blocks(ctx,p,c,tmp,off,obs,match,neural,14,15)
    np.testing.assert_array_equal(ix,iy)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(x[:,16:29],alt[:,16:29])
    print('Original / aligned logit SD',x[:,8].std(),alt[:,8].std(),flush=True)
    X=torch.as_tensor(alt,device='cuda')
    post[ix]=sum(predict(restore(s),X) for s in SEEDS)/len(SEEDS)
    prob=np.load(ROOT/'structural/pred.npy',mmap_mode='r')[:off[-1]]
    alt=aggregate(ctx,p,c,prev,off,prob,neural,post,rows).astype('f2')
    np.save(V13/'aligned_15.npy',alt)
    p,c,y,ctx=[load('test',k) for k in ('ptr','cand','labels','ctx')]
    cold=cold_rows(c,p,15)
    z=np.load(V12S/'recheck/scores.npy')
    m=metrics(p,y,z)
    w=np.diff(p)
    mask=np.repeat(w>2,w)
    inputs=features(15,w[w>2],ctx[w>2,3])
    results=[]
    for name in ['original','aligned']:
        if name=='aligned':inputs[:,:32]=alt
        pred=sum(infer(residual(s),inputs) for s in NETS)/len(NETS)
        for alpha in [.1,.25,.5,1.]:
            candidate=z.copy()
            candidate[mask]+=np.clip(alpha*pred,-.6,.6)
            r=report(candidate,m,p,y,ctx,cold)
            results.append(dict(mode=name,weight=alpha,**r))
            print(name,alpha,*(round(r[k],7) for k in ('delta','cold','long')),flush=True)
    (V13/'alignment.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':run()
