"""Validate a widened model in mixed precision and recheck outliers in FP32."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from train_context import build_model, evaluate, audit_expansion
from src.slates import Slates,feature_flags
from src.context_ranker import extend_neighbor_weights


def verify(config):
    args=SimpleNamespace(**json.loads(config.read_text()))
    args.cache=Path(args.cache)
    source=Path(args.extend_from)
    cfg=SimpleNamespace(**json.loads((source/'config.json').read_text()))
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    model=build_model(args)
    state=torch.load(source/'best.pth',map_location=args.device,weights_only=True)
    model.load_state_dict(extend_neighbor_weights(state,model.slate_attention))
    dev=Slates(args.cache,'test',args.device,**feature_flags(args))
    report,values=evaluate(model,dev,args.batch)
    expected=torch.tensor(np.load(source/'dev.npy'),device=args.device)
    check=audit_expansion(model,dev,cfg,state,values,expected,args.device)
    baseline=json.loads((source/'best.json').read_text())
    diff={k:report[k]-baseline[k] for k in ('auc','mrr','ndcg5','ndcg10')}
    print(json.dumps(dict(source=str(source),config=str(config),delta=diff,**check),indent=2),flush=True)
    if max(map(abs,diff.values()))>1e-5 or check['mean_bf16_error']>.001:
        raise ValueError('Warm-start rankings differ from source')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('config',type=Path)
    verify(parser.parse_args().config)
