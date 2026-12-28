"""Paired history refresh and duplicate-interest check on a temporal proxy and dev."""
from pathlib import Path
import sys,json
from types import SimpleNamespace
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.history_v12 import baseline,load,V12,V9,OUT,digest,metrics,SELECTED
from scripts.replay_history_v12 import append_clicks,change,build_model,evaluate,Slates,feature_flags,feedback

def merge_earlier(ctx,hist,train,p,c,y,cutoff):
    # Snapshot comparison operates on prior history lengths; it never looks at a later interaction.
    ix=np.flatnonzero(y)
    r=np.searchsorted(p,ix,side='right')-1
    ok=train[r,2]//86400<=cutoff
    ix,r=ix[ok],r[ok]
    prior=train[r]
    u,first=np.unique(prior[:,1],return_index=True)
    match=np.searchsorted(u,ctx[:,1]).clip(max=len(u)-1)
    same=ctx[:,1]==u[match]
    n=prior[first[match],3]
    old=same&(ctx[:,3]==n)
    if (same&(ctx[:,3]<n)).any():raise ValueError('Shortened historical snapshot')
    if np.any(old):
        out=hist.copy()
        cnt=np.zeros(len(ctx),np.int64)
        out[old],cnt[old]=append_clicks(ctx[old],hist[old],prior[:,1],prior[:,2],c[ix])
    else:
        out=hist
        cnt=np.zeros(len(ctx),np.int64)
    return out,cnt,dict(matched=int(same.sum()),supplemented=int(old.sum()),already_updated=int((same&~old).sum()))

def histories(split,cutoff,rows=None):
    train,p,c,y=[load('train',k) for k in ('ctx','ptr','cand','labels')]
    ctx,hist=load(split,'ctx'),load(split,'hist')
    if rows is not None:ctx,hist=ctx[rows],hist[rows]
    if np.any(ctx[:,2]//86400<=cutoff):raise ValueError('Chronology violation')
    return merge_earlier(ctx,hist,train,p,c,y,cutoff)

@torch.inference_mode()
def temporal(b):
    parent=V9.parent/'temporal_fusion_v5'
    ref=json.loads((V9.parent/'v6/early.json').read_text())
    cfg=SimpleNamespace(**json.loads((parent/'config.json').read_text()))
    assert cfg.last_day==11 and not cfg.ip2 and ref['checkpoint_sha256']==digest(parent/'best.pth')
    cfg.cache=OUT
    cfg.device='cuda'
    rows=b.rows[b.val]
    h,cnt,summary=histories('train',12,rows)
    print('Temporal coverage',summary,flush=True)
    torch.set_float32_matmul_precision('high')
    model=build_model(cfg)
    model.load_state_dict(torch.load(parent/'best.pth',map_location='cuda',weights_only=True))
    data=Slates(OUT,'train',read_labels=False,row_indices=rows,**feature_flags(cfg))
    _,orig=evaluate(model,data,cfg.batch)
    saved=np.load(V9.parent/'v6/early.npy',mmap_mode='r')[b.ix[b.mask]]
    assert np.abs(orig.cpu().numpy()-saved).mean()<.001
    data.hist=torch.tensor(h,device='cuda')
    data.ctx[:,3]+=torch.tensor(cnt,device='cuda').int()
    _,new=evaluate(model,data,cfg.batch)
    delta=(new-orig).cpu().numpy()
    np.save(V12/'temporal_delta.npy',delta)
    return delta

def audit(day):
    b=baseline(day)
    if day==14:
        delta=temporal(b)
    else:
        delta=np.load(V12/'updated_history_delta.npy')
        from scripts.replay_history_v12 import refresh
        h,cnt,summary=histories('test',14)
        print('Dev coverage',summary,flush=True)
        a,k=refresh()
        np.testing.assert_array_equal(a,h)
        np.testing.assert_array_equal(k,cnt)
    known=feedback(np.load(V9/f'known_{b.split}.npy',mmap_mode='r'),json.loads((V9/'feedback.json').read_text())['coefs'])[b.mask]
    known[np.repeat(np.diff(b.ptr)<=2,np.diff(b.ptr))]=0
    refreshed=metrics(b.ptr,b.labels,b.base+delta)
    out=[]
    for weight in (0.,.25,.5,.75,1.):
        z=b.base+delta+np.float32(weight-1.)*known
        m=metrics(b.ptr,b.labels,z)
        d=m[:,0]-b.ref[:,0]
        u=b.ctx[b.val,1]
        w=np.diff(b.ptr)
        q=change(u,m[:,0]-refreshed[:,0])
        entry=dict(weight=weight,**dict(zip(['auc','mrr','ndcg5','ndcg10'],m.mean(0))),**change(u,d),
                   after_refresh=q,cold=d[b.cold[b.val]&(w>2)].mean(),wide=d[w>40].mean(),gains=(m-b.ref).mean(0).tolist())
        print(day,weight,entry['auc'],entry['delta'],'vs refreshed',q['delta'],q['ci95'],flush=True)
        out.append(entry)
    (V12/f'temporal_{day}.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':
    for d in (14,15):audit(d)
    info=histories('official_test',14)[2]
    print('Public test coverage',info,flush=True)
    (V12/'coverage.json').write_text(json.dumps(info,indent=2))
