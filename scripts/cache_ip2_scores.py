"""Compute the frozen IP2 logits for ensembling, using the original 50-click window."""
import argparse
from pathlib import Path
import sys
import json
import numpy as np
import torch
from encode_mind import load_ip2, ROOT, OUT
from src.slates import Slates, rank_metrics, summarize


@torch.inference_mode()
def run(args):
    info=json.loads((args.cache/'articles.json').read_text())
    model, _, digest = load_ip2(Path(info['run']),args.root,args.device)
    if digest!=info['ip2_sha256']:
        raise ValueError('Changed IP2 checkpoint')
    text,ent = torch.from_numpy(np.load(args.cache/'ip2.npy')).to(args.device).float().chunk(2,-1)
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=args.device.startswith('cuda')):
        w = model.cand_cast(torch.cat([text,ent],-1)).sigmoid()
        news = w*text+(1-w)*ent
        for split in args.splits:
            d = Slates(args.cache,split,args.device,exposure=False)
            scores = torch.full((len(d.ids)+1,),torch.nan,device=args.device)
            metrics = torch.empty(d.n,4,device=args.device)
            for ix,pos,mask,h,c,y,_,ctx in d.batches(1024):
                h=h[:,-50:]
                u,v = model.get_user_vector(text[h],h!=0,ent[h])
                a=model.hist_cast(torch.cat([u,v],-1)).sigmoid()
                user = a*u+(1-a)*v
                logits = torch.bmm(news[c],user.unsqueeze(-1)).squeeze(-1).float()
                scores.scatter_(0,pos.masked_fill(~mask,len(d.ids)).flatten(),logits.flatten())
                if y is not None:
                    metrics[ix]=rank_metrics(logits,y,mask)
            if not scores[:-1].isfinite().all():
                raise FloatingPointError('Unfilled or nonfinite predictions')
            np.save(args.cache/split/'ip2_scores.npy', scores[:-1].cpu().numpy())
            print(split, summarize(metrics,d.ctx) if d.y is not None else len(d.ids),flush=True)
            del d


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('splits',nargs='+',choices=['test','official_test'])
    p.add_argument('--cache',type=Path,default=OUT)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    run(p.parse_args())
