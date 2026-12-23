"""Select on full dev and report performance on the subset with unseen news."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

from cache_mind import OUT
from pair_route import route
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.slates import Slates,rank_metrics,summarize

BASE=Path('outputs/rerank')


def original_grid():
    # IP2, content V2, hybrid V2, hybrid depth, hybrid coexposure, new content.
    yield [.1,.45,.45,0,0,0]
    for anchor in [
        [.1,.45,0,.45,0,0], [.1,.45,0,0,.45,0], [.1,0,0,0,.45,.45],
        [.1,0,0,.45,0,.45], [.1,0,.45,0,0,.45], [0,0,0,0,.5,.5],
        [.1,.2,0,.15,.3,.25], [.1,.15,.1,.1,.25,.3],
        [.05,.15,.1,.15,.25,.3], [.1,.2,.1,0,.3,.3], [.1,.15,0,0,.35,.4],
        [.1,0,0,.15,.3,.45], [.1,.15,0,.2,.25,.3],
        [.15,.1,0,.1,.3,.35], [.1,.1,0,.1,.3,.4], [.05,.1,0,.15,.3,.4],
        [.1,.1,0,.15,.2,.45], [.1,.1,0,.05,.2,.55], [.1,.1,0,0,.2,.6],
        [.1,0,0,0,.3,.6], [.1,0,0,.15,.15,.6], [.1,0,0,0,.2,.7],
        [.05,0,0,0,.35,.6], [0,.1,0,.1,.35,.45],
    ]:
        assert abs(sum(anchor)-1)<1e-7
        yield anchor


def base_grid():
    for w in original_grid():
        yield w+[0]
        if w[4]>=.2:
            # Replace the coexposure-only branch or keep half for diversity.
            for retained in (0,.5):
                yield [*w[:4],w[4]*retained,w[5],w[4]*(1-retained)]
    yield [.1,0,0,0,0,.3,.6]
    yield [.1,.15,0,0,0,.2,.55]
    yield [.1,.2,0,.1,0,.2,.4]
    yield [.05,.15,0,.1,.05,.25,.4]


def grid():
    for row in base_grid():
        yield row+[0.]
    # Compare the warm-started content ranker at several hybrid weights.
    for alpha in (.2,.3,.4,.45,.5,.55,.6,.7):
        yield [.1,0,0,0,0,0,alpha,.9-alpha]
        yield [0,0,0,0,0,0,alpha,1-alpha]
    for v in (.1,.2):
        for alpha in (.3,.4,.5):
            yield [.1,0,0,0,0,v,alpha,.9-v-alpha]
            yield [.1,v,0,0,0,0,alpha,.9-v-alpha]
            yield [.1,0,0,v,0,0,alpha,.9-v-alpha]


@torch.inference_mode()
def select(out,content,cache,device):
    runs=[BASE/'v2_selected/content',BASE/'v2_selected/hybrid',BASE/'hybrid_depth',
          BASE/'hybrid_coex',content,BASE/'hybrid_joint',BASE/'content_neighbors']
    for run in runs[2:]:
        if run.with_suffix('.exit').read_text().strip()!='0':
            raise ValueError(f'Incomplete run {run}')
    out.mkdir(parents=True,exist_ok=False)
    dst=[out/name for name in ['content_v2','hybrid_v2','hybrid_depth','hybrid_coex','content','hybrid_joint','content_neighbors']]
    evaluate_grid(out,runs,dst,cache,device,list(grid()),.7727026552976346)


@torch.inference_mode()
def evaluate_grid(out,runs,dst,cache,device,weights,expected,check_late=False):
    if (len(runs)!=len(dst) or not weights or any(len(w)!=1+len(dst) or min(w)<0 or
            not np.isfinite(w).all() or abs(sum(w)-1)>1e-6 for w in weights)):
        raise ValueError('Incorrect model layout or blend weights')
    for source,target in zip(runs,dst):
        target.mkdir()
        for f in ('config.json','best.pth','best.json','dev.npy'):
            shutil.copy2(source/f,target/f)
    d=Slates(cache,'test',device,exposure=False)
    seen=torch.tensor(np.bincount(np.load(cache/'train/cand.npy',mmap_mode='r'),
                                 minlength=int(d.ids.max())+1)>0,device=device)
    paths=[cache/'test/ip2_scores.npy']+[path/'dev.npy' for path in dst]
    preds=torch.stack([torch.tensor(np.load(path),device=device) for path in paths])
    if preds.shape[1]!=len(d.ids) or not preds.isfinite().all():
        raise ValueError('Missing predictions')
    override=np.zeros(len(d.ids),np.float32)
    info=route(override,cache,'test',device)
    override=torch.tensor(override,device=device)
    stats=torch.empty(len(weights),d.n,5,device=device)
    majority=torch.zeros(d.n,dtype=torch.bool,device=device)
    for ix,pos,mask,h,c,y,_,ctx in d.batches(2048,budget=160000):
        new=mask&~seen[c]
        majority[ix]=2*new.sum(1)>mask.sum(1)
        p=preds[:,pos]
        forced=override[pos]
        for j,w in enumerate(weights):
            score=sum(z*weight for z,weight in zip(p,w) if weight)
            score=torch.where(forced!=0,forced,score)
            stats[j,ix,:4]=rank_metrics(score,y,mask)
            stats[j,ix,4]=rank_metrics(score,y&new,new)[:,0]
    rows=[]
    late=d.ctx[:,2].remainder(86400)>=17*3600
    for w,mat in zip(weights,stats):
        rows.append(dict(weights=w,**summarize(mat[:,:4],d.ctx),
                         new_only_auc=mat[:,4].double().nanmean().item(),
                         majority_unseen=mat[majority,0].double().mean().item(),
                         width2=mat[d.width==2,0].double().mean().item()))
        if check_late:
            rows[-1].update(early_auc=mat[~late,0].double().mean().item(),
                            late_auc=mat[late,0].double().mean().item())
    if abs(rows[0]['auc']-expected)>1e-6:
        raise RuntimeError('Routed control did not reproduce')
    keys=['ip2']+list(map(str,dst))
    # Avoid selecting by a tiny dev increase that comes with poorer cold-item ranking.
    keep=[x for x in rows if x['new_only_auc']>=rows[0]['new_only_auc']-0.0005
          and x['majority_unseen']>=rows[0]['majority_unseen']-0.002]
    if check_late:
        # Late impressions carry the majority of the cold-news-heavy lists.
        keep=[x for x in keep if x['late_auc']>=rows[0]['late_auc'] and
              x['early_auc']>=rows[0]['early_auc']]
    selected=max(keep,key=lambda x:x['auc'])
    (out/'grid.json').write_text(json.dumps(dict(models=keys,route=info,rows=rows),indent=2))
    (out/'selection.json').write_text(json.dumps(selected,indent=2))
    blend={key:w for key,w in zip(keys,selected['weights']) if w}
    (out/'blend.json').write_text(json.dumps(blend,indent=2))
    print(json.dumps(dict(control=rows[0],highest=max(rows,key=lambda x:x['auc']),selected=selected),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--content',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=OUT)
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    select(a.out,a.content,a.cache,a.device)
