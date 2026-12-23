"""Local rank export for a frozen blend. No network operations or submissions."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from cache_mind import ROOT,OUT
from train_context import build_model,evaluate
from src.slates import feature_flags, Slates
from src.submission import ranks_from_scores,pack_prediction
from src.rank_writer import write_hidden_ranks
from evaluate_rankings import evaluate as evaluate_file


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            digest.update(chunk)
    return digest.hexdigest()


def export(args):
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    torch.set_float32_matmul_precision('high')
    blend=json.loads(args.blend.read_text())
    if not blend or any(not np.isfinite(w) or w<0 for w in blend.values()) or sum(blend.values())<=0:
        raise ValueError('Blend must have nonnegative finite weights with a positive sum')
    split=args.split
    directory=args.cache/split
    ptr=np.load(directory/'ptr.npy')
    ctx=np.load(directory/'ctx.npy')
    ids=np.load(directory/'cand.npy',mmap_mode='r')
    scores=np.zeros(len(ids),np.float32)
    report=dict(split=split,impressions=len(ctx),candidates=len(ids),models={},official_score=None)
    for name,weight in blend.items():
        print('Scoring',name,weight,flush=True)
        if name=='ip2':
            path=directory/'ip2_scores.npy'
            pred=np.load(path)
            report['models'][name]=dict(weight=weight,logits_sha256=sha(path),
                                       source=json.loads((args.cache/'articles.json').read_text()))
        else:
            run=Path(name)
            cfg=SimpleNamespace(**json.loads((run/'config.json').read_text()))
            cfg.cache,cfg.device=args.cache,args.device
            model=build_model(cfg)
            path=run/'best.pth'
            digest=sha(path)
            model.load_state_dict(torch.load(path,weights_only=True,map_location=args.device))
            d=Slates(args.cache,split,args.device,**feature_flags(cfg))
            metrics,values=evaluate(model,d,cfg.batch)
            pred=values.cpu().numpy()
            if digest!=sha(path):
                raise RuntimeError('Weight file changed during evaluation')
            if split=='test':
                saved=np.load(run/'dev.npy')
                if not np.allclose(pred,saved,rtol=1e-5,atol=1e-5):
                    raise RuntimeError(f'Dev predictions do not reproduce: max error {abs(pred-saved).max()}')
            report['models'][name]=dict(weight=weight,checkpoint_sha256=digest,metrics=metrics,
                                       config_sha256=sha(run/'config.json'))
            del d,model,values
        if pred.shape!=scores.shape or not np.isfinite(pred).all():
            raise RuntimeError('Invalid prediction coverage')
        scores+=weight*pred
    if getattr(args,'pair_route',False):
        from pair_route import route
        report['pair_route']=route(scores,args.cache,split,args.device)
        print(report['pair_route'],flush=True)
    behavior=args.root/split/'behaviors.tsv'
    report['behavior_sha256']=sha(behavior)
    tmp=out/'prediction.txt.partial'
    if split=='official_test':
        print('Writing and validating all hidden ranks',flush=True)
        write_hidden_ranks(directory,behavior,scores,tmp)
    else:
        with tmp.open('w') as f, behavior.open() as source:
            for j,line in enumerate(source):
                fields=line.rstrip('\r\n').split('\t')
                left,right=ptr[j:j+2]
                names=fields[4].split()
                if (int(fields[0])!=ctx[j,0] or right-left!=len(names)
                    or [int(x[1:].split('-')[0]) for x in names]!=ids[left:right].tolist()):
                    raise ValueError(f'Raw candidate IDs or order differ at row {j}')
                ranks=ranks_from_scores(scores[left:right])
                f.write(fields[0]+' ['+','.join(map(str,ranks))+']\n')
    txt=out/'prediction.txt'
    if split=='test':
        result=evaluate_file(tmp,behavior,out/'metrics.json')
        report['dev']=result['groups']['all']
        if report['dev']['impressions']!=len(ctx):
            raise ValueError('Coverage mismatch')
    tmp.replace(txt)
    report['prediction_sha256']=sha(txt)
    if split=='test':
        result['predictions']=str(txt.resolve())
        (out/'metrics.json').write_text(json.dumps(result,indent=2))
    else:
        pack_prediction(txt,out/'prediction.zip')
        report['submission_sha256']=sha(out/'prediction.zip')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--blend',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',choices=['test','official_test'],default='test')
    p.add_argument('--device',default='cuda')
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--cache',type=Path,default=OUT)
    p.add_argument('--pair-route',action='store_true')
    export(p.parse_args())
