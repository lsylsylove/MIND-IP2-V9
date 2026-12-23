"""Measure reader/article affinity and smooth it over strictly past audiences."""
import argparse
import ctypes
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from .cache_mind import OUT
else:
    from cache_mind import OUT
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.slates import Slates


@torch.inference_mode()
def encode(root,split,device):
    # Estimate a fixed baseline on pre-period histories, never on candidate clicks.
    hist=np.load(root/'train/hist.npy',mmap_mode='r')[:100000]
    meta=torch.tensor(np.load(root/'meta.npy'),device=device)
    freq=torch.tensor(np.bincount(hist.ravel(),minlength=len(meta)),device=device).float()
    freq[0]=0
    freq/=freq.sum()
    vecs=[]
    for name in ['semantic','bge']:
        vec=torch.tensor(np.load(root/(name+'.npy')),device=device).float()
        v=F.normalize(vec-freq@vec,dim=-1)
        v[0]=0
        vecs.append(v.half())
    tags=meta[:,1]
    pop=torch.zeros(int(tags.max())+1,device=device)
    pop.scatter_add_(0,tags.long(),freq)
    d=Slates(root,split,device,exposure=False,read_labels=False)
    result=torch.full((len(d.ids)+1,4),torch.nan,dtype=torch.float16,device=device)
    for ix,pos,mask,h,c,_,_,ctx in d.batches(2048,budget=150000):
        valid=h!=0
        n=valid.sum(1,keepdim=True)
        matches=(tags[c][:,:,None]==tags[h][:,None,:])&valid[:,None,:]
        sub=(matches.sum(-1)-n*pop[tags[c]])/(n+2)
        sims=[torch.bmm(v[c],v[h].transpose(1,2)) for v in vecs]
        # Scale raw means to approximately unit standard deviation.
        avg=[s.sum(-1,dtype=torch.float32)/n.clamp_min(1) for s in sims]
        peak=(sims[0].amax(-1)+sims[1].amax(-1)).float()
        feat=torch.stack([avg[0]*20,avg[1]*20,sub*10,peak*2],-1)
        dst=pos.masked_fill(~mask,len(d.ids))
        result[dst.flatten()]=feat.reshape(-1,4).half()
    if not torch.isfinite(result[:-1]).all():
        raise ValueError('Nonfinite affinity')
    return result[:-1].cpu().numpy()


def aggregate(ctx,ptr,cand,values):
    if (ptr[0] or ptr[-1]!=len(cand) or len(ptr)!=len(ctx)+1 or
        (np.diff(ptr)<=0).any() or cand.min()<0 or values.shape!=(len(cand),4)):
        raise ValueError('Invalid input')
    t=np.ascontiguousarray(ctx[:,2],np.int32)
    order=t.argsort(kind='stable').astype(np.int32)
    result=np.empty((len(cand),16),np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'affinity.so'
        src=Path(__file__).resolve().parents[1]/'src/affinity.cpp'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(src),'-o',str(lib)],check=True)
        func=ctypes.CDLL(str(lib)).affinity
        func.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*6
        func.restype=None
        args=[t,order,np.ascontiguousarray(ptr,np.int64),np.ascontiguousarray(cand,np.int32),
              np.ascontiguousarray(values,np.float32),result]
        func(len(ctx),int(cand.max())+1,*(a.ctypes.data for a in args))
    return result


def build(root,device):
    splits=['train','test','official_test']
    def read(key):
        return [np.load(root/s/(key+'.npy'),mmap_mode='r') for s in splits]
    ptr=np.r_[0,np.concatenate([np.diff(p) for p in read('ptr')]).cumsum()]
    sizes=np.cumsum([0]+[len(c) for c in read('cand')])
    raw=np.empty((ptr[-1],4),np.float32)
    for s,start,end in zip(splits,sizes,sizes[1:]):
        raw[start:end]=encode(root,s,device)
        print(s,'affinity',raw[start:end].mean(0,dtype=np.float64),flush=True)
    result=aggregate(np.concatenate(read('ctx')),ptr,np.concatenate(read('cand')),raw)
    for s,start,end in zip(splits,sizes,sizes[1:]):
        values=result[start:end].astype(np.float16)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite affinity statistics')
        tmp=root/s/'affinity.partial.npy'
        np.save(tmp,values)
        tmp.replace(root/s/'affinity.npy')
        print(s,values.shape,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=OUT)
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    build(a.cache,a.device)
