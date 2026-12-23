"""Score a frozen context ranker in bounded memory, retaining raw row order."""
import argparse
from pathlib import Path
import hashlib
import json
import sys
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.train_context import build_model, evaluate
from src.slates import Slates, feature_flags


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):
            h.update(block)
    return h.hexdigest()


@torch.inference_mode()
def predict(run,split,out,chunk=200000,device='cuda'):
    cfg=SimpleNamespace(**json.loads((run/'config.json').read_text()))
    if split=='train' and (cfg.ip2 or cfg.last_day>=14):
        raise ValueError('Need an early temporal model without supervised IP2 features')
    cfg.cache, cfg.device=Path(cfg.cache),device
    ptr=np.load(cfg.cache/split/'ptr.npy')
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix('.partial.npy')
    if out.exists() or tmp.exists():
        raise FileExistsError(out)
    torch.set_float32_matmul_precision('high')
    model=build_model(cfg)
    checkpoint=run/'best.pth'
    sha=digest(checkpoint)
    model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location=device))
    scores=np.lib.format.open_memmap(tmp,mode='w+',shape=(int(ptr[-1]),),dtype=np.float32)
    for start in range(0,len(ptr)-1,chunk):
        stop=min(start+chunk,len(ptr)-1)
        data=Slates(cfg.cache,split,device,read_labels=False,row_range=(start,stop),**feature_flags(cfg))
        _,pred=evaluate(model,data,cfg.batch)
        scores[ptr[start]:ptr[stop]]=pred.cpu().numpy()
        del data,pred
        peak=torch.cuda.max_memory_reserved()/2**30 if device.startswith('cuda') else 0
        print(run.name,split,stop,len(ptr)-1,'peak GiB',round(peak,2),flush=True)
    scores.flush()
    assert digest(checkpoint)==sha and np.isfinite(scores).all()
    report=dict(run=str(run),split=split,last_day=cfg.last_day,ip2=cfg.ip2,checkpoint_sha256=sha,
                config_sha256=digest(run/'config.json'),chunk=chunk,sha256=digest(tmp))
    if split=='test':
        saved=np.load(run/'dev.npy',mmap_mode='r')
        report.update(max_abs=float(abs(scores-saved).max()),mae=float(abs(scores-saved).mean()))
    tmp.replace(out)
    out.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('split',choices=['train','test','official_test'])
    p.add_argument('out',type=Path)
    p.add_argument('--chunk',type=int,default=200000)
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    predict(**vars(a))
