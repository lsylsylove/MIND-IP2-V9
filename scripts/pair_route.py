"""Two-candidate routing based only on public histories and earlier displayed pairs."""
import hashlib
from pathlib import Path

import numpy as np

if __package__:
    from .pair_interest import affinities, preceding_mean
else:
    from pair_interest import affinities, preceding_mean


def pair_rows(cache,split):
    def read(key):
        return np.load(cache/split/(key+'.npy'),mmap_mode='r')
    ptr=read('ptr')
    rows=np.flatnonzero(np.diff(ptr)==2)
    pos=ptr[rows,None]+np.arange(2)
    cand=read('cand')[pos]
    pos=np.take_along_axis(pos,cand.argsort(axis=1),axis=1)
    return read('ctx')[rows,2],read('hist')[rows],read('cand')[pos],pos


def margins(time,cand,individual,names):
    cols=[names.index(k) for k in ('semantic_center_mean','bge_center_mean','subcategory_resid')]
    x=individual[:,cols].astype(np.float64)
    scale=x[time//86400<=11].std(axis=0).clip(min=1e-6)
    interest=(x/scale)@np.array([2.,1.,1.])
    key=cand[:,0].astype(np.int64)*1000000+cand[:,1]
    prev=preceding_mean(key,time,interest[:,None],30)[:,0]
    return prev+.025*interest


def route(scores,cache,split,device):
    parts=[pair_rows(cache,s) for s in (['train','test'] if split=='test' else ['train','test','official_test'])]
    time,h,c,pos=map(np.concatenate,zip(*parts))
    individual,names=affinities(cache,h,c,device)
    start=sum(len(a[0]) for a in parts[:-1])
    margin=margins(time,c,individual,names)[start:]
    if not np.isfinite(margin).all():
        raise ValueError('Invalid pair scores')
    selected=margin!=0
    idx=pos[start:][selected]
    scores[idx[:,0]]=margin[selected]
    scores[idx[:,1]]=-margin[selected]
    return dict(method='prior_pair_interest',code_sha256=hashlib.sha256(
        Path(__file__).read_bytes()+Path(__file__).with_name('pair_interest.py').read_bytes()).hexdigest(),
        rows=len(margin),replaced=int(selected.sum()))
