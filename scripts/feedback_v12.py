"""Use signed earlier training choices to personalize updates from completed returns."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from scipy.sparse import csr_matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.history_v12 import V12,V9,load,digest,OUT
from scripts.collaborative_v11 import basis,device_sparse,DATA,ROOT
from scripts.build_v11 import response,corpus,priors

def label_matrix(ctx,p,c,y,until,n,nusers):
    rows=np.flatnonzero(ctx[:,2]//86400<=until)
    if len(rows)==0 or ctx[rows,1].max()>=nusers:raise ValueError('Missing training period or reader')
    w=np.diff(p)[rows]
    offsets=np.r_[0,w.cumsum()]
    pos=np.repeat(p[rows]-offsets[:-1],w)+np.arange(offsets[-1])
    y0=y[pos].astype('f')
    positives=np.add.reduceat(y0,offsets[:-1])
    if np.any((positives==0)|(positives>=w)):raise ValueError('Need both classes')
    wt=np.where(y0>0,1.,-np.repeat(positives/(w-positives),w)).astype('f')
    users=np.repeat(ctx[rows,1],w)
    ids=c[pos]
    shape=(nusers,n)
    ix=y0>0
    clicked=csr_matrix((y0[ix],(users[ix],ids[ix])),shape=shape)
    signed=csr_matrix((wt,(users,ids)),shape=shape)
    signed.eliminate_zeros()
    return clicked,signed

@torch.inference_mode()
def fit(until):
    dest=V12/f'people_{until}.npy'
    if dest.exists():raise FileExistsError(dest)
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(1773)
    ctx,p,c,y=[load('train',k) for k in ('ctx','ptr','cand','labels')]
    meta=np.load(OUT/'meta.npy')
    click,signed=label_matrix(ctx,p,c,y,until,len(meta),int(ctx[:,1].max())+1)
    print('Clicked and signed edges',until,click.nnz,signed.nnz,flush=True)
    raw,_=basis(click,steps=8,rank=65)
    a=device_sparse(click,'cuda')
    v=a@raw
    active=(v.abs().sum(-1)>0)
    v=normalize(((v-v[active].mean(0))/v[active].std(0).clamp_min(1.e-9)).clamp(-5,5))
    v[~active]=0
    b=device_sparse(signed,'cuda')
    vec=torch.tensor(np.load(V9/'basis.npy'),device='cuda')
    text=normalize(b@vec[:,64:].contiguous())
    tags=np.unique(meta[:,1],return_inverse=True)[1]
    encoded=torch.nn.functional.one_hot(torch.tensor(tags,device='cuda')).float()
    freq=torch.tensor(np.asarray(click.sum(0)).ravel(),device='cuda')
    cov=encoded.T@(freq[:,None]*encoded)
    popular=torch.diag(cov).topk(32).indices
    topic=normalize(b@encoded[:,popular].contiguous())
    emb=torch.cat([text,topic,v],-1)
    assert torch.isfinite(emb).all()
    print('Fitted',emb.shape,'active',int(active.sum()),'peak',torch.cuda.max_memory_reserved()/2**30,flush=True)
    np.save(dest,emb.cpu().numpy())
    dest.with_suffix('.json').write_text(json.dumps(dict(until=until,sha256=digest(dest),code=digest(Path(__file__))),indent=2))

def features(until,hidden=False):
    if hidden and until!=14:raise ValueError('Invalid final cutoff')
    dest=V12/f'people_{until}.npy'
    info=json.loads(dest.with_suffix('.json').read_text())
    assert info['until']==until and info['code']==digest(Path(__file__)) and info['sha256']==digest(dest)
    splits=['train']+(['test'] if until==14 else [])+(['official_test'] if hidden else [])
    ctx,p,c=corpus(splits)
    prev=np.load(DATA/'transitions/previous.npy')[:len(ctx)].copy()
    off=np.load(DATA/'transitions/offsets.npy')[:len(ctx)+1]
    prob=np.load(ROOT/'structural/pred.npy',mmap_mode='r')[:off[-1]]
    neural=np.concatenate([np.load(ROOT/'early.npy')]+[priors(s)[0] for s in splits[1:]])
    profiles=np.load(dest,mmap_mode='r')
    prof=np.zeros((len(ctx),160),np.float32)
    # Training labels through the cutoff cannot contribute responses before or at the cutoff.
    ok=(ctx[:,2]//86400>until)&(ctx[:,1]<len(profiles))
    for i in range(0,len(ok),200000):
        use=np.flatnonzero(ok[i:i+200000])+i
        prof[use]=profiles[ctx[use,1]]
    day=ctx[:,2]//86400
    keep=(prev>=0)&(day[prev]>until)
    prev[~keep]=-1
    prob=prob[np.repeat(keep,np.diff(off))]
    off=np.r_[0,np.cumsum(np.diff(off)*keep)]
    rows=np.flatnonzero((day>=(14 if until==12 else 15))&(np.diff(p)>2))
    print('Responses',until,len(rows),keep.sum(),flush=True)
    z=response(ctx,p,c,prev,off,prob,neural,prof,rows)
    ptr=np.r_[0,np.diff(p)[rows].cumsum()]
    for d in np.unique(day[rows]):
        ix=np.flatnonzero(day[rows]==d)
        path=V12/f'personal_{d}.npy'
        w=np.diff(ptr)[ix]
        loc=np.r_[0,w.cumsum()]
        shape=(int(loc[-1]),18)
        exists=path.exists()
        if exists:
            out=np.load(path,mmap_mode='r')
            assert out.shape==shape
        else:out=np.lib.format.open_memmap(path.with_suffix('.part.npy'),mode='w+',dtype='f2',shape=shape)
        for i in range(0,len(ix),15000):
            r=ix[i:i+15000]
            idx=np.repeat(ptr[r]-loc[i:i+len(r)],w[i:i+len(r)])+np.arange(loc[i],loc[i+len(r)])
            a=z[idx].astype('f2')
            if not np.isfinite(a).all():raise ValueError('Invalid response')
            sl=slice(loc[i],loc[i+len(r)])
            if exists:np.testing.assert_array_equal(out[sl],a)
            else:out[sl]=a
        if not exists:
            out.flush()
            path.with_suffix('.part.npy').replace(path)
        print('Verified' if exists else 'Saved',d,shape,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='fit':fit(int(sys.argv[2]))
    elif sys.argv[1]=='features':features(int(sys.argv[2]),'--hidden' in sys.argv)
