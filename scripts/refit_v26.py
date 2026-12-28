"""Match the history coverage of the training offset to that of the inference model."""
from pathlib import Path
import numpy as np
import torch,sys,json
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.temporal_v12 import histories,build_model,evaluate,Slates,feature_flags
from scripts.interest_v25 import V25,OUT,query,digest
from scripts.events_v23 import WARM,ROOT
V26=V25.parent/'v26'

def run():
    split,rows,w,pos=query(13)
    h,n,report=histories(split,12,rows)
    cfg=SimpleNamespace(**json.loads((WARM/'config.json').read_text()))
    ref=json.loads((ROOT/'early.json').read_text())
    assert cfg.last_day==11 and not cfg.ip2 and ref['checkpoint_sha256']==digest(WARM/'best.pth')
    cfg.cache=OUT
    torch.set_float32_matmul_precision('high')
    model=build_model(cfg)
    model.load_state_dict(torch.load(WARM/'best.pth',map_location='cuda',weights_only=True))
    print('Reloaded early checkpoint',len(rows),report,flush=True)
    data=Slates(OUT,split,read_labels=False,row_indices=rows,**feature_flags(cfg))
    _,a=evaluate(model,data,cfg.batch)
    mae=np.abs(a.cpu().numpy()-np.load(ROOT/'early.npy',mmap_mode='r')[pos]).mean()
    assert mae<.001
    data.hist=torch.tensor(h,device='cuda')
    data.ctx[:,3]+=torch.tensor(n,device='cuda').int()
    _,b=evaluate(model,data,cfg.batch)
    shift=(b-a).cpu().numpy()
    assert np.isfinite(shift).all() and not shift[np.repeat(n==0,w)].any()
    np.save(V26/'refresh.npy',shift)
    print('Replay MAE',mae,'history change',np.abs(shift).mean(),flush=True)
if __name__=='__main__':run()
