"""Learn reader neighborhoods from co-clicks in fixed pre-period histories."""
import json,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.build_v10 import ROOT,DATA,load,digest
from scripts.residual_tree import OUT
V11=ROOT.parent/'v11'
CACHE=DATA.parent/'cache_v11'
V10=ROOT.parent/'v10_selected'


def matrix(hist,n):
    row,pos=np.nonzero(hist)
    x=csr_matrix((np.ones(len(row),np.float32),(row,hist[row,pos])),shape=(len(hist),n))
    x.sum_duplicates()
    x.data[:]=1.
    return x

def normalized(x,damp=30.):
    count=np.asarray(x.sum(0)).ravel().astype('f')
    length=np.asarray(x.sum(1)).ravel().astype('f')
    a=x.multiply((1./np.sqrt(length+3.))[:,None]).multiply((1./np.sqrt(count+damp))[None,:])
    return a.tocsr(),count

def device_sparse(x,dev):
    return torch.sparse_csr_tensor(torch.as_tensor(x.indptr,device=dev),torch.as_tensor(x.indices,device=dev),
                                   torch.as_tensor(x.data,device=dev),size=x.shape,device=dev)

@torch.no_grad()
def basis(x,dev='cuda',steps=9,rank=128):
    a,cnt=normalized(x)
    mx=device_sparse(a,dev)
    mt=device_sparse(a.T.tocsr(),dev)
    q=torch.randn(x.shape[1],rank,device=dev)
    for j in range(steps):
        q=torch.linalg.qr(mt@(mx@q),mode='reduced').Q.contiguous()
        if j in (0,steps-1):print('Iteration',j+1,float(q[:,0].norm()),flush=True)
    b=mx@q
    eig,rotate=torch.linalg.eigh(b.T@b)
    eig=eig.flip(0).clamp_min(1.e-8)
    transform=q@rotate.flip(1)
    # The dominant mode tracks global activity. Drop it before comparing tastes.
    item=transform[:,1:]/torch.as_tensor(cnt+30.,device=dev).sqrt()[:,None]
    item[cnt==0]=0.
    assert torch.isfinite(item).all()
    return item.contiguous(),eig

def raw(x,embedding,dev):
    return device_sparse(x,dev)@embedding

def project(x,mu,std):
    z=(x-mu)/(std+1.e-9)
    z[x.abs().sum(1)==0]=0
    z=z.clamp(-6.,6.)
    return torch.cat([F.normalize(z[:,:64]),F.normalize(z[:,:32]),F.normalize(z[:,32:96])],1)

@torch.no_grad()
def run():
    torch.cuda.set_per_process_memory_fraction(.08)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(803)
    CACHE.mkdir(exist_ok=True)
    ctx=load('train','ctx')
    rows=np.flatnonzero(ctx[:,2]//86400<=11)
    rows=rows[np.unique(ctx[rows,1],return_index=True)[1]]
    rows=rows[ctx[rows,3]>0]
    assert (ctx[rows,2]//86400<=11).all()
    n=len(np.load(OUT/'meta.npy'))
    h=load('train','hist')[rows]
    x=matrix(h,n)
    print('Early unique readers, articles, edges',x.shape,x.nnz,flush=True)
    item,eig=basis(x)
    z=raw(x,item,'cuda')
    mu=z.mean(0)
    sd=z.std(0)
    print('Eigenvalues',eig[:10].cpu().tolist(),flush=True)
    dest=V11/'spectral.npz'
    assert not dest.exists()
    np.savez(dest,item=item.cpu().numpy(),mu=mu.cpu().numpy(),std=sd.cpu().numpy(),eig=eig.cpu().numpy())
    cfg=dict(last_day=11,readers=len(rows),edges=x.nnz,seed=803,steps=9,sha256=digest(dest),code=digest(Path(__file__)))
    (V11/'spectral.json').write_text(json.dumps(cfg,indent=2))
    print('Peak GiB',torch.cuda.max_memory_reserved()/2**30,flush=True)

@torch.no_grad()
def encode(split):
    torch.cuda.set_per_process_memory_fraction(.08)
    torch.set_float32_matmul_precision('highest')
    cfg=json.loads((V11/'spectral.json').read_text())
    assert cfg['sha256']==digest(V11/'spectral.npz') and cfg['last_day']==11
    with np.load(V11/'spectral.npz') as data:
        item,mu,sd=[torch.tensor(data[k],device='cuda') for k in ['item','mu','std']]
    hist=load(split,'hist')
    ctx=load(split,'ctx')
    # Encode only unique readers, then use the same vector for identical histories.
    _,index,inverse=np.unique(ctx[:,1],return_index=True,return_inverse=True)
    assert not (ctx[:,3]!=ctx[index[inverse],3]).any()
    encoded=np.empty((len(index),160),np.float32)
    for start in range(0,len(index),50000):
        sl=slice(start,start+50000)
        a=raw(matrix(hist[index[sl]],len(item)),item,'cuda')
        encoded[sl]=project(a,mu,sd).cpu().numpy()
    assert np.isfinite(encoded).all()
    path=CACHE/f'profiles_{split}.npy'
    if path.exists():raise FileExistsError(path)
    dst=np.lib.format.open_memmap(path.with_suffix('.partial.npy'),'w+',dtype='f',shape=(len(ctx),160))
    for i in range(0,len(ctx),100000):
        sl=slice(i,i+100000)
        np.testing.assert_array_equal(hist[sl],hist[index[inverse[sl]]])
        dst[sl]=encoded[inverse[sl]]
    dst.flush()
    path.with_suffix('.partial.npy').replace(path)
    print('Encoded',split,len(ctx),len(index),flush=True)

if __name__=='__main__':
    if len(sys.argv)==1:run()
    else:
        for s in sys.argv[1:]:encode(s)
