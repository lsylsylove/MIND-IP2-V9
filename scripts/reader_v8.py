"""Measure reader interest from inferred prior clicks on completed visits only."""
import sys,json
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.build_v8 import OUT,ROOT,DATA,load,corpus
from scripts.score_v6 import dev_scores
from scripts.residual_tree import row_auc
from scripts.compare_transfer import change
from scripts.cache_mind import OUT as CACHE


def previous(ctx,events,query,k=8):
    uid,t=ctx[:,1],ctx[:,2]
    stride=int(t.max())+1
    key=uid.astype(np.int64)*stride+t
    order=events[np.argsort(key[events],kind='stable')]
    if not len(order):return np.full((len(query),k),-1,dtype=np.int64)
    i=np.searchsorted(key[order],key[query],side='left')[:,None]-np.arange(1,k+1)
    r=order[i.clip(min=0)]
    return np.where((i>=0)&(uid[r]==uid[query,None])&(t[r]<t[query,None]),r,-1)


def profiles(ctx,ptr,c,prev,off,prob,neural,query):
    events=np.flatnonzero((prev>=0)&(ctx[prev,2]//86400>=12))
    old=prev[events]
    widths=np.diff(off)[events]
    assert np.array_equal(np.diff(ptr)[old],widths) and (ctx[old,2]<ctx[events,2]).all()
    assert (ctx[old,1]==ctx[events,1]).all()
    local=np.r_[0,widths.cumsum()]
    ix=np.repeat(ptr[old]-local[:-1],widths)+np.arange(local[-1])
    z=prob[np.repeat(off[events]-local[:-1],widths)+np.arange(local[-1])].clip(.00001,.99999)
    # A prospective prior from the earlier list is updated once its return has ended.
    logit=np.log(z)-np.log1p(-z)+neural[ix]
    peak=np.maximum.reduceat(logit,local[:-1])
    rel=np.exp(logit-np.repeat(peak,widths))
    norm=np.add.reduceat(rel,local[:-1])
    maxima=np.flatnonzero(rel==1)
    top=maxima[np.searchsorted(maxima,local[:-1])]
    article=np.zeros(len(ctx)+1,np.int32)
    strength=np.zeros(len(ctx)+1,np.float32)
    article[events]=c[ix[top]]
    strength[events]=1/norm
    recent=previous(ctx,events,query)
    hist=article[recent]
    conf=strength[recent]
    gap=ctx[query,2,None]-ctx[recent,2]
    return hist,conf,np.where(recent>=0,gap,0)


@torch.no_grad()
def compute(p,c,rows,history,confidence,gap):
    # Several recency and confidence weightings of the same past articles.
    vectors=torch.from_numpy(np.load(CACHE/'semantic.npy')).cuda().float()
    vectors=torch.nn.functional.normalize(vectors,dim=1).half()
    meta=torch.from_numpy(np.load(CACHE/'meta.npy')).cuda()
    width=np.diff(p)[rows]
    off=np.r_[0,width.cumsum()]
    values=np.zeros((off[-1],8),np.float32)
    active=np.flatnonzero(history[:,0]!=0)
    print('Readers with prior evidence',len(active),len(rows),flush=True)
    for start in range(0,len(active),4096):
        a=active[start:start+4096]
        k=rows[a]
        w=width[a]
        ptr=np.r_[0,w.cumsum()]
        base=np.arange(ptr[-1])
        b=np.repeat(p[k]-ptr[:-1],w)+base
        dest=np.repeat(off[a]-ptr[:-1],w)+base
        item=torch.as_tensor(c[b],device='cuda',dtype=torch.long)
        h=torch.as_tensor(history[a],device='cuda',dtype=torch.long)
        wt=torch.as_tensor(confidence[a],device='cuda')
        decay=torch.as_tensor(gap[a],device='cuda').float()
        which=torch.as_tensor(np.repeat(np.arange(len(a)),w),device='cuda')
        conf=wt/(1+wt.sum(1,keepdim=True)).sqrt()
        weights=torch.stack([conf,conf*torch.exp(-decay/1800.),conf.square(),conf*(wt>.7)],-1)
        v=torch.bmm(weights.transpose(1,2).half(),vectors[h]).float()
        sim=(v[which]*vectors[item,None,:].float()).sum(-1)
        same=(item[:,None]==h[which])
        sim-=(weights[which]*same[:,:,None]).sum(1)
        cat=(meta[item,0,None]==meta[h[which],0])&~same
        sub=(meta[item,1,None]==meta[h[which],1])&~same
        result=torch.cat([sim,(cat[:,:,None]*weights[which,:,:2]).sum(1),
                          (sub[:,:,None]*weights[which,:,:2]).sum(1)],1)
        values[dest]=result.cpu().numpy()
    return off,values


def audit(split):
    temporal=split=='train'
    splits=['train'] if temporal else ['train','test']
    ctx,p,c=corpus(splits)
    logits=np.load(ROOT/'early.npy')
    if not temporal:logits=np.r_[logits,dev_scores()]
    prev=np.load(DATA/'transitions/previous.npy')[:len(ctx)]
    off=np.load(DATA/'transitions/offsets.npy')[:len(ctx)+1]
    prob=np.load(ROOT/'structural/pred.npy')[:off[-1]]
    rows=np.flatnonzero((ctx[:,2]//86400==(14 if temporal else 15))&(np.diff(p)>2))
    h,conf,gap=profiles(ctx,p,c,prev,off,prob,logits,rows)
    ptr,z=compute(p,c,rows,h,conf,gap)
    local=rows-len(ctx)+len(load(split,'ctx'))
    ix=np.repeat(load(split,'ptr')[local]-ptr[:-1],np.diff(ptr))+np.arange(ptr[-1])
    y=load(split,'labels')[ix]
    if temporal:
        base=logits[ix]+np.load(ROOT.parent/'v7_return_calibration/learned/train_delta.npy')
    else:
        base=np.load(ROOT.parent/'v7_selected/recheck/scores.npy')[ix]
    active=h[:,0]>0
    old=row_auc(ptr,y,base)
    print('Reference',old.mean(),old[active].mean(),flush=True)
    np.save(OUT/f'reader_{split}.npy',z.astype('f2'))
    report={}
    for j in range(z.shape[1]):
        for alpha in ([.5,1.5] if j<4 else [.15,.5]):
            new=row_auc(ptr,y,base+np.float32(alpha)*z[:,j])
            result=change(ctx[rows,1],new-old)
            result['active']=(new-old)[active].mean()
            print(j,alpha,result['delta'],result['ci95'],result['active'],flush=True)
            report[f'{j}_{alpha}']=result
    (OUT/f'reader_{split}.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    for s in ['train','test']:audit(s)
