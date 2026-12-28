"""Simulate a refreshed history on day 15 using days 9-14 only. No hidden histories or labels."""
import sys,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.history_v12 import V12,V9,SELECTED,load,digest,metrics,OUT
from scripts.fusion_v9 import ExtendedData,extended
from scripts.train_context import build_model,evaluate
from src.slates import Slates,feature_flags
from scripts.fit_v9 import feedback
from scripts.compare_transfer import change

def append_clicks(ctx,history,users,times,clicks):
    if len(ctx)!=len(history) or len(users)!=len(times) or len(times)!=len(clicks) or not len(clicks) or min(ctx[:,2])<=max(times):
        raise ValueError('Invalid time cut or mismatched dimensions')
    order=np.lexsort((times,users))
    lo=np.searchsorted(users[order],ctx[:,1])
    hi=np.searchsorted(users[order],ctx[:,1],side='right')
    width=history.shape[1]
    cnt=hi-lo
    out=np.empty_like(history)
    for i in range(0,len(history),16384):
        sl=slice(i,i+16384)
        pos=np.arange(width)[None,:]+cnt[sl,None]
        valid=pos>=width
        x=np.take_along_axis(history[sl],np.minimum(pos,width-1),axis=1)
        j=lo[sl,None]+pos-width
        x[valid]=clicks[order[j[valid]]]
        out[sl]=x
    return out,cnt

def refresh():
    train,p,c,y=[load('train',k) for k in ('ctx','ptr','cand','labels')]
    pos=np.flatnonzero(y)
    r=np.searchsorted(p,pos,side='right')-1
    ctx,h=[load('test',k) for k in ('ctx','hist')]
    assert np.all(train[r,2]//86400<=14)
    return append_clicks(ctx,h,train[r,1],train[r,2],c[pos])

@torch.inference_mode()
def score(parent,h,cnt):
    cfg=SimpleNamespace(**json.loads((parent/'config.json').read_text()))
    cfg.cache=OUT
    cfg.device='cuda'
    special=parent==V9/'fusion'
    if special:
        net,_=extended(cfg)
        scale=torch.load(parent/'scale.pt',map_location='cuda',weights_only=True)
    else:net=build_model(cfg)
    net.load_state_dict(torch.load(parent/'best.pth',map_location='cuda',weights_only=True))
    dev=np.load(parent/'dev.npy',mmap_mode='r')
    new=np.zeros_like(dev)
    p=load('test','ptr')
    for start in range(0,len(h),80000):
        stop=min(start+80000,len(h))
        span=(start,stop)
        data=ExtendedData(cfg,'test',scale,span=span) if special else Slates(OUT,'test','cuda',read_labels=False,row_range=span,**feature_flags(cfg))
        data.y=None
        _,a=evaluate(net,data,cfg.batch)
        err=np.abs(a.cpu().numpy()-dev[p[start]:p[stop]])
        if err.mean()>.001:raise ValueError('Replay failed')
        data.hist=torch.tensor(h[start:stop],device='cuda')
        data.ctx[:,3]+=torch.tensor(cnt[start:stop],device='cuda').int()
        _,b=evaluate(net,data,cfg.batch)
        new[p[start]:p[stop]]=(b-a).cpu().numpy()
        del data,a,b
        print(parent.name,stop,round(float(err.mean()),7),'peak',round(torch.cuda.max_memory_reserved()/2**30,2),flush=True)
    return new

def run():
    torch.cuda.set_per_process_memory_fraction(.16)
    torch.set_float32_matmul_precision('high')
    h,cnt=refresh()
    ctx,p,y=[load('test',k) for k in ('ctx','ptr','labels')]
    source=SELECTED/'recheck'
    scores=np.load(source/'scores.npy')
    base=metrics(p,y,scores)
    model=json.loads((source/'report.json').read_text())['models']
    delta=np.zeros_like(scores)
    parents=[V9/'fusion']+[V9.parent/'v5_selected'/s for s in ['fusion_v5','hybrid_v4','content_v5','bge_v5']]
    for parent in parents:
        info=model[str(parent)]
        assert digest(parent/'best.pth')==info['checkpoint_sha256']
        delta+=info['weight']*score(parent,h,cnt)
        torch.cuda.empty_cache()
    delta[np.repeat(np.diff(p)<=2,np.diff(p))]=0
    assert not delta[np.repeat(cnt==0,np.diff(p))].any()
    np.save(V12/'updated_history_delta.npy',delta)
    known=feedback(np.load(V9/'known_test.npy',mmap_mode='r'),json.loads((V9/'feedback.json').read_text())['coefs'])
    known[np.repeat(np.diff(p)<=2,np.diff(p))]=0
    summary=[]
    for gain in (0.,.5,1.):
        for weight in (0.,.25,.5,.75,1.):
            m=metrics(p,y,scores+gain*delta+(weight-1.)*known)
            r=dict(refresh=gain,personal=weight,auc=m[:,0].mean(),mrr=m[:,1].mean(),**change(ctx[:,1],m[:,0]-base[:,0]))
            summary.append(r)
            print('History',gain,'personal',weight,round(r['auc'],7),round(r['delta'],7),flush=True)
    (V12/'refresh.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':run()
