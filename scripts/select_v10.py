"""Choose a candidate on the same full dev and time-held-out cohorts as V9."""
from pathlib import Path
import sys,json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.train_v10 import V9,V10,CACHE,load,digest,Calibrator,frame,infer,Score,change
from scripts.gated_v10 import Gate,inputs
from scripts.metrics_v10 import metrics
SELECTED=V9.parent/'v10_selected'

def restore(name):
    net={'conditional':Calibrator,'gated':Gate}[name]
    path=V10/name
    cfg=json.loads((path/'config.json').read_text())
    script='train' if name=='conditional' else 'gated'
    assert cfg['source']==digest(V9/'selection.json') and cfg['code']==digest(Path('scripts')/f'{script}_v10.py')
    state=torch.load(path/'best.pth',map_location='cuda',weights_only=True)
    m=net(state['scale']).cuda()
    m.load_state_dict(state)
    return m.eval()

def cold_rows(ids,ptr,day):
    a=load('train','cand')
    if day==14:
        ctx=load('train','ctx')
        a=a[np.repeat(ctx[:,2]//86400<=12,np.diff(load('train','ptr')))]
    seen=np.bincount(a,minlength=int(ids.max())+1)>0
    return 2*np.add.reduceat(seen[ids],ptr[:-1],dtype=np.int32)<np.diff(ptr)

def candidates():
    # The cold and all-news alternatives use the same two training cutoffs.
    for gate,direct in [(0.,.24),(0.,.4),(.25,0.),(.50,0.),(.75,0.),(.25,.15),(.4,.15)]:
        for conditional in [0.,.25,.5]:
            yield dict(gate=gate,direct=direct,conditional=conditional)

def correction(gate,direct,cond,cold,cfg):
    delta=np.float32(cfg['gate'])*gate+np.float32(cfg['direct'])*direct
    delta[cold]+=np.float32(cfg['conditional'])*cond[cold]
    return np.clip(delta,-.6,.6)

def evaluate(temporal):
    day=14 if temporal else 15
    split='train' if temporal else 'test'
    if temporal:
        b=Score(True)
        keep=b.late
        ix=np.repeat(keep,b.w)
        w=b.w[keep]
        base=b.base[ix]
        y=b.y[ix]
        ctx=b.ctx[keep]
        p=np.r_[0,w.cumsum()]
        cold=b.cold[keep]
        full=np.flatnonzero(b.valid)
        sub=np.flatnonzero(ix)
        multi=np.ones(len(y),bool)
        del b
    else:
        ctx,p,y,c=[load('test',k) for k in ['ctx','ptr','labels','cand']]
        w=np.diff(p)
        multi=np.repeat(w>2,w)
        cold=cold_rows(c,p,day)
        base=np.load(V9/'recheck/scores.npy')
        full=np.flatnonzero(multi)
        sub=slice(None)
    val=metrics(p,y,base)
    assert abs(val[:,0].mean()-(.763248232165008+.0036291942845343805 if temporal else .8039197666159641))<1e-10
    a=np.load(CACHE/f'slate_{day}.npy',mmap_mode='r')
    direct=a[sub,0].astype('f')
    if temporal:
        bp=load(split,'ptr')
        earlier=load(split,'ctx')
        selected=(np.diff(bp)>2)&(earlier[:,2]//86400==14)
        wh=np.diff(bp)[selected]
        hh=earlier[selected,3]
        x=frame(day,split,full,wh,hh)
        cond=infer(restore('conditional'),x[sub])
        gate=np.load(V10/'gated/late.npy')
        np.testing.assert_allclose((metrics(p,y,base+cond)[:,0]-val[:,0]).mean(),json.loads((V10/'conditional/best.json').read_text())['delta'],atol=1e-10,rtol=0)
    else:
        cond,gate=[np.load(V10/n/'dev.npy') for n in ['conditional','gated']]
    mask=np.repeat(cold,w)[multi]
    shifted=[]
    print('Start',day,len(w),val.mean(0),flush=True)
    for cfg in candidates():
        z=base.copy()
        z[multi]+=correction(gate,direct,cond,mask,cfg)
        m=metrics(p,y,z)
        d=m[:,0]-val[:,0]
        r=dict(**cfg,**dict(zip(['auc','mrr','ndcg5','ndcg10'],m.mean(0))),**change(ctx[:,1],d),
               cold=d[cold].mean(),wide=d[w>40].mean(),late=d[ctx[:,2]%86400>=17*3600].mean(),empty=d[ctx[:,3]==0].mean(),
               small=d[w<=10].mean(),ranking_gains=(m-val).mean(0).tolist())
        print(day,tuple(cfg.values()),*(round(r[k],7) for k in ('delta','cold','wide','late','mrr')),flush=True)
        shifted.append(r)
    (V10/f'selection_{day}.json').write_text(json.dumps(shifted,indent=2))

if __name__=='__main__':
    torch.set_float32_matmul_precision('highest')
    evaluate(sys.argv[1]=='14')
