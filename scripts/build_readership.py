"""Compute causal reader-to-audience similarity without candidate labels."""
import argparse
import ctypes
from pathlib import Path
import tempfile
import subprocess

import numpy as np
import torch
import torch.nn.functional as F
if __package__:
    from .cache_mind import OUT
else:
    from cache_mind import OUT


@torch.inference_mode()
def project(root,device):
    # Both centering and the basis are fitted to training histories only.
    sample=torch.tensor(np.load(root/'train/hist.npy',mmap_mode='r')[:100000],device=device)
    parts=[]
    for key in ['semantic','bge']:
        vec=torch.tensor(np.load(root/f'{key}.npy'),device=device).float()
        freq=torch.bincount(sample.ravel().long(),minlength=len(vec)).float()
        freq[0]=0
        centered=F.normalize(vec-(freq/freq.sum())@vec,dim=1)
        centered[0]=0
        parts.append(centered)
    vec=torch.cat(parts,1)
    def sample_profiles(x):
        return torch.cat([F.normalize(vec[batch].sum(1),dim=1) for batch in x.split(1024)])
    base=sample_profiles(sample)
    # Damp rather than fully whiten low-variance directions.
    spectrum,basis=torch.linalg.eigh((base.T@base)/len(base))
    projection=basis[:,-64:]*(spectrum[-64:]+1e-5).pow(-.25)
    projected=vec@projection
    projected[0]=0
    articles=F.normalize(projected,dim=1).cpu().numpy()
    profiles=[]
    for split in ('train','test','official_test'):
        hist=np.load(root/split/'hist.npy',mmap_mode='r')
        values=np.empty((len(hist),64),np.float32)
        for i in range(0,len(hist),16384):
            x=torch.tensor(hist[i:i+16384],device=device)
            values[i:i+len(x)]=F.normalize(projected[x].sum(1),dim=1).cpu().numpy()
        profiles.append(values)
        print('Projected',split,values.shape,flush=True)
    return np.concatenate(profiles),articles


def aggregate(ctx,ptr,cand,profiles,articles):
    if (profiles.shape!=(len(ctx),64) or articles.ndim!=2 or articles.shape[1]!=64 or
        len(ptr)!=len(ctx)+1 or ptr[0] or ptr[-1]!=len(cand) or (np.diff(ptr)<=0).any()
        or cand.min()<0 or cand.max()>=len(articles)):
        raise ValueError('Invalid article or history index')
    times=np.ascontiguousarray(ctx[:,2],np.int32)
    order=times.argsort(kind='stable').astype(np.int32)
    valid=np.ascontiguousarray(ctx[:,3]>0,np.int32)
    result=np.empty((len(cand),16),np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(__file__).resolve().parents[1]/'src/readership.cpp'
        lib=Path(tmp)/'readership.so'
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-shared',str(src),'-o',str(lib)],check=True)
        func=ctypes.CDLL(str(lib)).readership
        func.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*8
        func.restype=None
        args=[times,order,np.ascontiguousarray(ptr,np.int64),np.ascontiguousarray(cand,np.int32),
              np.ascontiguousarray(profiles,np.float32),np.ascontiguousarray(articles,np.float32),valid,result]
        func(len(ctx),len(articles),*(x.ctypes.data for x in args))
    return result


def build(root,device):
    splits=['train','test','official_test']
    def read(key):
        return [np.load(root/s/(key+'.npy'),mmap_mode='r') for s in splits]
    profiles,articles=project(root,device)
    if device.startswith('cuda'):
        torch.cuda.empty_cache()
    ptr=np.r_[0,np.concatenate([np.diff(p) for p in read('ptr')]).cumsum()]
    sizes=np.cumsum([0]+[len(c) for c in read('cand')])
    result=aggregate(np.concatenate(read('ctx')),ptr,np.concatenate(read('cand')),profiles,articles)
    for s,start,end in zip(splits,sizes,sizes[1:]):
        values=result[start:end].astype(np.float16)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite reader profiles')
        tmp=root/s/'readership.partial.npy'
        np.save(tmp,values)
        tmp.replace(root/s/'readership.npy')
        print(s,values.shape,flush=True)
        del values


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=OUT)
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    build(a.cache,a.device)
