"""Measure model transfer across time gaps using labeled train/dev impressions only."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from train_context import build_model
from src.slates import feature_flags, Slates,rank_metrics,summarize


@torch.inference_mode()
def audit(run,device):
    cfg=SimpleNamespace(**json.loads((run/'config.json').read_text()))
    if cfg.last_day>=14 or cfg.ip2:
        raise ValueError('Use an early cutoff with no supervised IP2 features')
    cfg.cache=Path(cfg.cache)
    cfg.device=device
    model=build_model(cfg)
    torch.set_float32_matmul_precision('high')
    model.load_state_dict(torch.load(run/'best.pth',weights_only=True,map_location=device))
    model.eval()
    out={}
    rows=[]
    for split in ['train','test']:
        d=Slates(cfg.cache,split,device,**feature_flags(cfg))
        days=d.ctx[:,2]//86400
        d.buckets=[(w,ix[days[ix]>cfg.last_day]) for w,ix in d.buckets]
        if split=='train':
            seen=torch.zeros(len(model.meta),dtype=torch.bool,device=device)
            seen[d.ids[torch.repeat_interleave(days<=cfg.last_day,d.width)]]=True
        metrics=torch.full((d.n,4),torch.nan,device=device)
        counts=torch.zeros(d.n,device=device)
        for ix,pos,mask,h,c,y,ex,ctx in d.batches(cfg.batch):
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.startswith('cuda')):
                logits=model(h,c,mask,ex,ctx)
            metrics[ix]=rank_metrics(logits,y,mask)
            counts[ix]=(mask & seen[c]).sum(1).float()
        for day in torch.unique(days).tolist():
            if day<=cfg.last_day:
                continue
            ix=days==day
            row=summarize(metrics[ix],d.ctx[ix])
            row['seen_fraction']=(counts[ix].sum()/d.width[ix].sum()).item()
            rows.append((d.ctx[ix,:3].cpu().numpy(), metrics[ix,0].cpu().numpy()))
            out[str(day)]=row
            print(day,row,flush=True)
        del d
    (run/'transfer.json').write_text(json.dumps(out,indent=2))
    np.savez(run/'transfer_rows.npz',ctx=np.concatenate([r[0] for r in rows]),
             auc=np.concatenate([r[1] for r in rows]))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    audit(a.run,a.device)
