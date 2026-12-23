"""Evaluate content affinity on two-article impressions, with chronological audience statistics."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
if __package__:
    from .cache_mind import OUT
else:
    from cache_mind import OUT


def preceding_mean(key,time,values,strength):
    """Mean for the same unordered article pair at strictly earlier timestamps."""
    order=np.lexsort((time,key))
    k,t=key[order],time[order]
    boundary=np.r_[True,k[1:]!=k[:-1]]
    ties=boundary.copy()
    ties[1:] |= t[1:]!=t[:-1]
    start=np.maximum.accumulate(np.arange(len(k))*boundary)
    end=np.maximum.accumulate(np.arange(len(k))*ties)
    cum=np.vstack((np.zeros((1,values.shape[1])),values[order].cumsum(axis=0,dtype=np.float64)))
    out=np.empty_like(values,dtype=np.float32)
    out[order]=(cum[end]-cum[start])/(end-start+strength)[:,None]
    return out


def load_rows(cache,split):
    get=lambda name:np.load(cache/split/(name+'.npy'),mmap_mode='r')
    ptr=get('ptr')
    rows=np.flatnonzero(np.diff(ptr)==2)
    pos=ptr[rows,None]+np.arange(2)
    c=get('cand')[pos]
    order=c.argsort(1)
    pos=np.take_along_axis(pos,order,axis=1)
    ctx=get('ctx')[rows]
    labels=get('labels')[pos[:,0]] if split!='official_test' else np.full(len(rows),-1,np.int8)
    return ctx,get('hist')[rows],get('cand')[pos],labels,pos


@torch.inference_mode()
def affinities(cache,h,c,device):
    hist=torch.tensor(h,device=device)
    cand=torch.tensor(c,device=device)
    meta=torch.tensor(np.load(cache/'meta.npy'),device=device)
    # Estimate the population profile from a fixed sample of training histories only.
    base=np.load(cache/'train/hist.npy',mmap_mode='r')[:100000]
    freq=torch.tensor(np.bincount(base.ravel(),minlength=len(meta)),device=device).float()
    freq[0]=0
    freq=freq/freq.sum()
    names,parts=[],[]
    for j,name in enumerate(['category','subcategory']):
        category=meta[:,j]
        pop=torch.zeros(int(category.max())+1,device=device)
        pop.scatter_add_(0,category.long(),freq)
        prob=pop[category[cand]].clamp_min(.0001)
        matches=(category[cand][:,:,None]==category[hist][:,None,:])&(hist[:,None,:]!=0)
        n=(hist!=0).sum(1,keepdim=True)
        rates=matches.sum(-1)
        parts.append(torch.stack([(rates-n*prob)/(n+2), (rates-n*prob)/(1+n*prob).sqrt(),
                                  ((rates+5*prob)/(prob*(n+5))).log()],-1).cpu().numpy())
        names.extend(name+'_'+x for x in ['resid','z','log'])
    for name in ['semantic','bge']:
        vec=torch.tensor(np.load(cache/(name+'.npy')),device=device).float()
        center=freq@vec
        centered=F.normalize(vec-center,dim=1)
        centered[0]=0
        for sub,v in [('raw',vec),('center',centered)]:
            blocks=[]
            for hi,ci in zip(hist.split(2048),cand.split(2048)):
                vhist=v[hi]
                valid=hi!=0
                size=valid.sum(1,keepdim=True).clamp_min(1)
                sim=torch.bmm(v[ci],vhist.transpose(1,2))
                avg=sim.sum(-1)/size
                recent=sim[:,:,-10:].sum(-1)/size.clamp_max(10)
                cos=(v[ci]*F.normalize(vhist.sum(1),dim=1)[:,None,:]).sum(-1)
                top=sim.topk(3,dim=-1).values
                blocks.append(torch.stack([avg,recent,cos,top[:,:,0],top.mean(2)],-1))
            parts.append(torch.cat(blocks).cpu().numpy())
            names.extend(name+'_'+sub+'_'+x for x in ['mean','recent','cos','max','top3'])
    x=np.concatenate(parts,-1)
    return x[:,0]-x[:,1],names


def build(cache,splits,device):
    ctx,h,c,y,pos=map(np.concatenate,zip(*(load_rows(cache,s) for s in splits)))
    x,names=affinities(cache,h,c,device)
    key=c[:,0].astype('int64')*1000000+c[:,1]
    prior=preceding_mean(key,ctx[:,2],x,30)
    return ctx,c,y,x,prior,names,pos


def study(cache,out,device):
    out.mkdir(exist_ok=True,parents=True)
    ctx,c,y,x,prior,names,pos=build(cache,['train','test'],device)
    day=ctx[:,2]//86400
    np.savez(out/'data.npz',ctx=ctx,c=c,y=y,x=x,prior=prior,names=names,pos=pos)
    reports={}
    for mode,data in [('individual',x),('pair',prior),('joint',np.c_[x,prior])]:
        for j,name in enumerate(names if mode!='joint' else []):
            margin=data[:,j]
            result=[]
            for d in range(12,16):
                ix=day==d
                result.append(round(float(((margin[ix]*(2*y[ix]-1)>0)+.5*(margin[ix]==0)).mean()),5))
            print(mode,name,result,flush=True)
        for end in [11,12,13,14]:
            tr=day<=end
            sd=data[tr].std(0).clip(min=.0001)
            clf=LogisticRegression(C=.002,fit_intercept=False,max_iter=200)
            clf.fit(data[tr]/sd,y[tr])
            score=clf.decision_function(data/sd)
            for d in range(end+1,16):
                ix=day==d
                auc=((score[ix]*(2*y[ix]-1)>0)+.5*(score[ix]==0)).mean()
                reports[f'{mode}_{end}_{d}']=dict(n=int(ix.sum()),auc=float(auc))
                print('fit',mode,end,d,round(float(auc),5),flush=True)
    (out/'results.json').write_text(json.dumps(reports,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=OUT)
    p.add_argument('--out',type=Path,default=Path('outputs/rerank/pair_interest'))
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    study(a.cache,a.out,a.device)
