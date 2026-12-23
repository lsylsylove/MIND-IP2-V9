"""Evaluate blends on all labeled impressions, plus a diagnostic restricted to unseen articles."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
if __package__:
    from .cache_mind import OUT
else:
    from cache_mind import OUT
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.slates import Slates, rank_metrics, summarize


@torch.inference_mode()
def compare(cache,paths,device,weights):
    d=Slates(cache,'test',device,exposure=False)
    seen=torch.zeros(int(d.ids.max())+1,device=device,dtype=torch.bool)
    train_ids=np.load(cache/'train/cand.npy',mmap_mode='r')
    seen=torch.tensor(np.bincount(train_ids,minlength=len(seen))>0,device=device)
    pred=torch.stack([torch.from_numpy(np.load(path)).to(device) for path in paths])
    if pred.shape[1]!=len(d.ids) or not pred.isfinite().all():
        raise ValueError('Invalid dev predictions')
    summary=torch.empty(len(weights),d.n,5,device=device)
    for ix,pos,mask,h,c,y,_,ctx in d.batches(2048,budget=160000):
        new=mask&~seen[c]
        p=pred[:,pos]
        for j,w in enumerate(weights):
            logits=sum(z*weight for z,weight in zip(p,w))
            summary[j,ix,:4]=rank_metrics(logits,y,mask)
            summary[j,ix,4]=rank_metrics(logits,y&new,new)[:,0]
    for w,mat in zip(weights,summary):
        print(json.dumps(dict(weights=w,**summarize(mat[:,:4],d.ctx),
                              new_only_auc=mat[:,4].double().nanmean().item())),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('paths',type=Path,nargs='+')
    p.add_argument('--cache',type=Path,default=OUT)
    p.add_argument('--device',default='cuda')
    p.add_argument('--weights',type=json.loads,default=[[1,0],[.75,.25],[.5,.5],[.25,.75],[0,1]])
    args=p.parse_args()
    if any(len(w)!=len(args.paths) for w in args.weights):
        p.error('Supply one weight per input file')
    compare(args.cache,args.paths,args.device,args.weights)
