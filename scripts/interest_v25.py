"""Measure lexical, entity and semantic links to earlier news at several levels of recency."""
from pathlib import Path
import numpy as np
from scipy import sparse
import sys,json,time
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.lexical_v25 import STORE,V25,OUT,load,digest
from scripts.temporal_v12 import histories
from scripts.train_offset_v21 import CUTOFF,tensor
from scripts.predict_v10 import indices
V9=V25.parent/'v9'
def query(day):
    split='train' if day<15 else ('test' if day==15 else 'official_test')
    ctx,p=load(split,'ctx'),load(split,'ptr')
    w=np.diff(p)
    r=np.flatnonzero((ctx[:,2]//86400==day)&(w>2)&((ctx[:,2]<CUTOFF) if day==13 else True))
    return split,r,w[r],indices(p,r)
def labeled(users,cutoff):
    ctx,p,y,c=[load('train',k) for k in ('ctx','ptr','labels','cand')]
    ix=np.flatnonzero(y)
    r=np.searchsorted(p,ix,side='right')-1
    keep=(ctx[r,2]//86400<=cutoff)
    t,u,ids=ctx[r[keep],2],ctx[r[keep],1],c[ix[keep]]
    order=np.lexsort((t,u))
    first=np.searchsorted(u[order],users)
    last=np.searchsorted(u[order],users,side='right')
    at=last[:,None]-np.arange(24,0,-1)
    return np.where(at>=first[:,None],ids[order[at.clip(min=0)]],0)
def lookup(keys,n,meta):
    info=json.loads((V25/'lexical.json').read_text())
    assert info['code']==digest(Path('scripts/lexical_v25.py'))
    for name in ('entity','title','body'):
        path=STORE/f'{name}.npz'
        assert info['sha'][name]==digest(path)
        x=sparse.load_npz(path)
        tbl=torch.zeros((len(keys),n),device='cuda',dtype=torch.float16)
        for i in range(0,len(keys),512):
            a=(x[keys[i:i+512]]@x.T).tocoo()
            tbl[i+tensor(a.row),tensor(a.col)]=tensor(a.data).half()
        yield name,tbl
        del tbl
    for name in ('semantic','bge','basis'):
        x=tensor(np.load((V9 if name=='basis' else OUT)/f'{name}.npy'))
        x=F.normalize(x.float()-x.float().mean(0),dim=-1).half()
        yield name,x[tensor(keys)]@x.T
    for i,name in enumerate(('category','subcategory')):
        yield name,(meta[tensor(keys),i,None]==meta[:,i][None,:]).half()
def summarize(table,cand,hist,valid):
    r=table[cand[:,None],hist].float().clamp_min(0)*valid
    best=r.topk(2,dim=1).values
    n=valid.sum(1).float()
    recent=valid[:,-5:].sum(1)
    return torch.stack((best[:,0],best[:,1],r.sum(1)/(n+3).sqrt(),r.square().sum(1)/(n+3).sqrt(),
                        r[:,-5:].sum(1)/(recent+1).sqrt(),r[:,-1]),1)
@torch.inference_mode()
def build(day):
    start=time.monotonic()
    split,rows,w,pos=query(day)
    h,_,report=histories(split,12 if day<=14 else 14,rows)
    clicks=labeled(load(split,'ctx')[rows,1],12 if day<=14 else 14)
    x=tensor(h[:,-80:])
    cl=tensor(clicks)
    raw=load(split,'cand')[pos]
    keys,index=np.unique(raw,return_inverse=True)
    m=tensor(np.load(OUT/'meta.npy'))
    print(day,'Queries',len(keys),len(pos),report,flush=True)
    ids=tensor(raw)
    cand=tensor(index.astype('i'))
    owner=tensor(np.repeat(np.arange(len(rows),dtype='i'),w))
    output=torch.empty((len(pos),96),dtype=torch.float16,device='cuda')
    for k,(name,table) in enumerate(lookup(keys,len(m),m)):
        for i in range(0,len(pos),131072):
            sl=slice(i,i+131072)
            r=owner[sl]
            for j,a in enumerate([x,cl]):
                history=a[r]
                ok=(history!=0)&(history!=ids[sl,None])
                off=12*k+6*j
                output[sl,off:off+6]=summarize(table,cand[sl],history,ok)
        print(day,name,round(time.monotonic()-start,1),flush=True)
        del table
    assert torch.isfinite(output).all()
    path=STORE/f'matches_{day}.npy'
    np.save(path,output.cpu().numpy())
    path.with_suffix('.json').write_text(json.dumps(dict(sha=digest(path),code=digest(Path(__file__)),lexical=digest(V25/'lexical.json'))))
    print('Saved',day,'peak GiB',torch.cuda.max_memory_allocated()/2**30,flush=True)
if __name__=='__main__':
    for day in map(int,sys.argv[1:]):build(day)
