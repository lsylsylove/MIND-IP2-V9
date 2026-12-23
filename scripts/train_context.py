"""Train a full-slate ranker on labeled MIND training days and validate on all of dev."""
import argparse
from pathlib import Path
import json
import time
import sys
import numpy as np
import torch
if __package__:
    from .cache_mind import OUT
else:
    from cache_mind import OUT

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.context_ranker import ContextRanker, list_loss, pair_loss, extend_neighbor_weights
from src.slates import feature_flags, Slates, rank_metrics, summarize, shard_batches


def build_model(args):
    def tensor(name):
        return torch.from_numpy(np.load(args.cache/(name+'.npy'))).to(args.device)
    semantic = tensor('semantic').float()*384**.5
    if getattr(args,'bge',False):
        bge=tensor('bge').float()
        # Learn centering constants from training articles only.
        idx=torch.tensor(np.unique(np.load(args.cache/'train/hist.npy',mmap_mode='r')[:20000]),device=args.device)
        bge=torch.nn.functional.normalize(bge-bge[idx[idx!=0]].mean(0),dim=-1)*bge.shape[1]**.5
        bge[0]=0
        semantic=torch.cat([semantic,bge],1)
    if args.ip2:
        raw=tensor('ip2').float()
        raw=(raw-raw[1:].mean(0))/raw[1:].std(0).clamp_min(.005)
        raw[0]=0
        semantic=torch.cat([semantic,raw.clamp(-5,5)],1)
    meta=tensor('meta')
    for col in [0,1]:
        meta[:,col]=torch.unique(meta[:,col],return_inverse=True)[1].int()
    return ContextRanker(semantic,meta,args.dim,args.dropout,args.history,slate_attention=getattr(args,'slate_attention',False),history_kernel=getattr(args,'history_kernel',False),**feature_flags(args)).to(args.device)


@torch.inference_mode()
def evaluate(model,data,batch,seen=None):
    model.eval()
    scores=torch.full((len(data.ids)+1,),torch.nan,device=data.device)
    metrics=torch.empty(data.n,4,device=data.device)
    fresh=torch.full((data.n,),torch.nan,device=data.device)
    for ix,pos,mask,h,c,y,ex,ctx in data.batches(batch):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=data.device.startswith('cuda')):
            logits=model(h,c,mask,ex,ctx)
        scores.scatter_(0,pos.masked_fill(~mask,len(data.ids)).flatten(),logits.flatten())
        if y is not None:
            metrics[ix]=rank_metrics(logits,y,mask)
            if seen is not None:
                new=mask&~seen[c]
                fresh[ix]=rank_metrics(logits,y&new,new)[:,0]
    if not scores[:-1].isfinite().all():
        raise FloatingPointError('Missing or invalid predictions')
    report=summarize(metrics,data.ctx) if data.y is not None else {}
    if data.y is not None:
        report['nonpair_auc']=metrics[data.width>2,0].double().mean().item()
    if seen is not None:
        valid=torch.isfinite(fresh)
        report.update(new_only_auc=fresh[valid].double().mean().item(),new_only_rows=int(valid.sum()))
    return report,scores[:-1]


@torch.inference_mode()
def audit_expansion(model,dev,cfg,state,actual,expected,device,added=1):
    """Recheck the largest BF16 discrepancies in paired full precision."""
    cfg.cache=Path(cfg.cache)
    cfg.device=device
    donor=build_model(cfg)
    donor.load_state_dict(state)
    donor.eval()
    model.eval()
    errors=(actual-expected).abs()
    # Audit every row over the original BF16 threshold, plus a systematic
    # sample and the largest 512 discrepancies even if below threshold.
    large=torch.where(errors>.03)[0]
    positions=torch.cat([large,errors.topk(min(512,len(errors))).indices])
    rows=torch.searchsorted(dev.ptr[1:],positions,right=True)
    rows=torch.unique(torch.cat([rows,torch.arange(0,dev.n,max(1,dev.n//256),device=device)]))
    original=torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    worst=0.
    try:
        for ix in rows.split(128):
            _,_,mask,h,c,_,ex,ctx=dev.batch(ix,int(dev.width[ix].max()))
            old=donor(h,c,mask,ex[:,:,:-16*added].contiguous(),ctx)
            new=model(h,c,mask,ex,ctx)
            torch.testing.assert_close(new[mask],old[mask],rtol=1e-5,atol=1e-4)
            worst=max(worst,(new[mask]-old[mask]).abs().max().item())
    finally:
        torch.set_float32_matmul_precision(original)
    return dict(large_bf16_errors=len(large),rows_checked=len(rows),max_fp32_error=worst,
                max_bf16_error=errors.max().item(),mean_bf16_error=errors.mean().item())


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_float32_matmul_precision('high')
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    model=build_model(args)
    if getattr(args,'extend_from',None):
        from types import SimpleNamespace
        import hashlib
        source=args.extend_from
        cfg=SimpleNamespace(**json.loads((source/'config.json').read_text()))
        before=[k for k,v in feature_flags(cfg).items() if v]
        after=[k for k,v in feature_flags(args).items() if v]
        added=after[len(before):]
        if (not added or before!=after[:len(before)] or
            any(k not in ('omission','revisit','visibility','overlap','readership','containment','neighbors') for k in added) or
            (len(added)>1 and not getattr(cfg,'slate_attention',False) and args.slate_attention) or
            (getattr(cfg,'slate_attention',False) and not args.slate_attention) or
            getattr(cfg,'history_kernel',False)!=args.history_kernel or
            any(getattr(args,k)!=getattr(cfg,k) for k in ('ip2','bge','history','dim','last_day'))):
            raise ValueError('Warm start requires a matching base without the appended feature family')
        ckpt=source/'best.pth'
        state=torch.load(ckpt,map_location=args.device,weights_only=True)
        expanded=state
        for _ in added:
            expanded=extend_neighbor_weights(expanded,model.slate_attention)
        model.load_state_dict(expanded)
        (out/'source.json').write_text(json.dumps(dict(path=str(ckpt),
            sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest()),indent=2))
    print('Loading data',flush=True)
    subset=None
    if args.last_day<14:
        timestamps=np.load(args.cache/'train/ctx.npy',mmap_mode='r')[:,2]
        subset=np.flatnonzero(timestamps//86400<=args.last_day)
    if getattr(args,'shard_rows',0):
        if subset is not None:
            raise ValueError('Use compact temporal mode or full sharded training')
        train=None
    else:
        train=Slates(args.cache,'train',args.device,row_indices=subset,**feature_flags(args))
    dev=Slates(args.cache,'test',args.device,**feature_flags(args))
    if getattr(args,'extend_from',None):
        report,actual=evaluate(model,dev,args.batch)
        expected=torch.tensor(np.load(args.extend_from/'dev.npy'),device=args.device)
        error=(expected-actual).abs().max().item()
        base=json.loads((args.extend_from/'best.json').read_text())
        print('Before fine-tuning',report,'max logit error',error,flush=True)
        # The widened layer can select a different BF16 reduction kernel.
        # Verify the actual donor function directly before accepting any mismatch.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if args.device.startswith('cuda') else []):
            check=audit_expansion(model,dev,cfg,state,actual,expected,args.device,len(added))
        print('Warm-start audit',check,flush=True)
        (out/'warm_start.json').write_text(json.dumps(check,indent=2))
        if (any(abs(report[k]-base[k])>1e-5 for k in ('auc','mrr','ndcg5','ndcg10'))
                or not np.isfinite(error) or check['mean_bf16_error']>.001):
            raise ValueError('Warm-start rankings differ from the source')
        del actual,expected
    if train is None:
        ids=np.load(args.cache/'train/cand.npy',mmap_mode='r')
        seen_ids=torch.as_tensor(np.unique(ids),device=args.device)
    else:
        seen_ids=train.ids
    seen=torch.zeros(len(model.meta),dtype=torch.bool,device=args.device)
    seen[seen_ids]=True
    if train is not None and getattr(args,'route_aware',False):
        # Pair impressions have a separate inference rule. Their direction
        # can swing with a single article pair, obscuring non-pair progress.
        train.buckets=[(w,ix[train.width[ix]>2]) for w,ix in train.buckets]
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01,fused=args.device.startswith('cuda'))
    best=-1
    if args.ema:
        from copy import deepcopy
        # Both networks use the same read-only article cache. Average only trainable parameters.
        ema=deepcopy(model,{id(buf):buf for buf in model.buffers()}).requires_grad_(False)
        avg_params=list(ema.parameters())
        params=list(model.parameters())
    print('Training',vars(args),flush=True)
    for epoch in range(1,args.epochs+1):
        model.train()
        t=time.monotonic()
        loss_sum=torch.zeros((),device=args.device)
        count=0
        batches=(train.batches(args.batch,True,args.budget) if train is not None else
                 shard_batches(args.cache,args.device,feature_flags(args),args.shard_rows,
                               args.batch,args.budget,args.route_aware))
        for step,(ix,pos,mask,h,c,y,ex,ctx) in enumerate(batches,1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=args.device.startswith('cuda')):
                if args.history_kernel:
                    score,interest=model(h,c,mask,ex,ctx,return_interest=True)
                else:
                    score=model(h,c,mask,ex,ctx)
                loss=list_loss(score,y,mask)
                if getattr(args,'pair_mix',0):
                    loss=(1-args.pair_mix)*loss+args.pair_mix*pair_loss(score,y,mask)
                if args.history_kernel:
                    loss=loss+.12*list_loss(interest,y,mask)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            opt.step()
            if args.ema:
                with torch.no_grad():
                    torch._foreach_lerp_(avg_params,params,1-args.ema)
            loss_sum+=loss.detach()*len(ix)
            count+=len(ix)
            if step==1 or step%200==0:
                print(f'epoch={epoch} step={step} impressions={count} loss={loss_sum.item()/count:.5f} '
                      f'norm={norm.item():.3f} rows/s={count/(time.monotonic()-t):.0f} '
                      f'peakGB={torch.cuda.max_memory_allocated()/1e9:.2f}',flush=True)
        selected=ema if args.ema else model
        report,scores=evaluate(selected,dev,args.batch,seen)
        report.update(epoch=epoch,train_rows=count,loss=loss_sum.item()/count,seconds=time.monotonic()-t)
        print(json.dumps(report),flush=True)
        with (out/'metrics.jsonl').open('a') as f:
            f.write(json.dumps(report)+'\n')
        criterion='nonpair_auc' if getattr(args,'route_aware',False) or getattr(args,'select_nonpair',False) else 'auc'
        if report[criterion]>best:
            best=report[criterion]
            torch.save(selected.state_dict(),out/'best.pth')
            np.save(out/'dev.npy',scores.cpu().numpy())
            (out/'best.json').write_text(json.dumps(report,indent=2))
        for g in opt.param_groups:
            g['lr']*=args.decay
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,
                        ema=ema.state_dict() if args.ema else None,
                        rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if args.device.startswith('cuda') else None,
                        numpy=np.random.get_state()),out/'latest.pt.tmp')
        (out/'latest.pt.tmp').replace(out/'latest.pt')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=OUT)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--batch',type=int,default=1024)
    p.add_argument('--budget',type=int,default=90000)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--decay',type=float,default=.8)
    p.add_argument('--dim',type=int,default=128)
    p.add_argument('--history',type=int,default=64)
    p.add_argument('--last-day',type=int,default=14,choices=range(9,15))
    p.add_argument('--dropout',type=float,default=.2)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--ip2',action='store_true')
    p.add_argument('--ema',type=float,default=0.)
    p.add_argument('--bge',action='store_true')
    p.add_argument('--audience',action='store_true')
    p.add_argument('--depth',action='store_true')
    p.add_argument('--coexposure',action='store_true')
    p.add_argument('--affinity',action='store_true')
    p.add_argument('--neighbors',action='store_true')
    p.add_argument('--shard-rows',type=int,default=0)
    p.add_argument('--omission',action='store_true')
    p.add_argument('--revisit',action='store_true')
    p.add_argument('--visibility',action='store_true')
    p.add_argument('--overlap',action='store_true')
    p.add_argument('--readership',action='store_true')
    p.add_argument('--containment',action='store_true')
    p.add_argument('--slate-attention',action='store_true')
    p.add_argument('--select-nonpair',action='store_true')
    p.add_argument('--route-aware',action='store_true')
    p.add_argument('--history-kernel',action='store_true')
    p.add_argument('--pair-mix',type=float,default=0.)
    p.add_argument('--extend-from',type=Path)
    args=p.parse_args()
    if not 0<=args.pair_mix<=1:
        p.error('Expected --pair-mix between 0 and 1')
    if args.ip2 and args.last_day<14:
        p.error('Frozen IP2 saw all six train days')
    train(args)
