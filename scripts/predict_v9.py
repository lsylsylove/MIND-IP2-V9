"""Compute personalization and reproduce the chosen neural checkpoint from disk."""
import json,sys
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.past_clicks_v9 import features,V9,load,OUT
from scripts.fusion_v9 import ExtendedData,evaluate,extended,digest,SOURCE


def historical():
    basis=np.load(V9/'basis.npy')
    dst=V9/'known_official_test.npy'
    assert not dst.exists()
    for s in ['test','official_test']:
        x=features(s,np.arange(len(load(s,'ctx'))),14,basis)
        if s=='test':
            np.testing.assert_array_equal(x,np.load(V9/f'known_{s}.npy'))
            print('Past click replay',x.shape,flush=True)
        else:
            np.save(dst,x)
            print(s,x.shape,digest(dst),flush=True)
        del x


def predict(run):
    torch.set_float32_matmul_precision('high')
    path=V9/run
    cfg=SimpleNamespace(**json.loads((path/'config.json').read_text()))
    cfg.cache=OUT
    cfg.device='cuda'
    assert cfg.source==digest(SOURCE/'best.pth')
    model,_=extended(cfg)
    model.load_state_dict(torch.load(path/'best.pth',map_location='cuda',weights_only=True))
    scale=torch.load(path/'scale.pt',map_location='cuda',weights_only=True)
    dst=path/'official_test.npy'
    assert not dst.exists()
    dev=ExtendedData(cfg,'test',scale)
    m,z=evaluate(model,dev,cfg.batch)
    np.testing.assert_array_equal(z.cpu().numpy(),np.load(path/'dev.npy'))
    print('Full dev neural replay',run,m,flush=True)
    del dev,z
    ptr=load('official_test','ptr')
    pred=np.full(ptr[-1],np.nan,np.float32)
    for start in range(0,len(ptr)-1,450000):
        end=min(start+450000,len(ptr)-1)
        data=ExtendedData(cfg,'official_test',scale,span=(start,end))
        assert data.y is None
        _,z=evaluate(model,data,cfg.batch)
        pred[ptr[start]:ptr[end]]=z.cpu().numpy()
        del data,z
        print(run,end,int(ptr[end]),flush=True)
    assert np.isfinite(pred).all()
    np.save(dst,pred)
    names=['best.pth','scale.pt','config.json','dev.npy','official_test.npy']
    (path/'replayed.json').write_text(json.dumps({k:digest(path/k) for k in names},indent=2))
if __name__=='__main__':
    if sys.argv[1]=='known':historical()
    else:predict(sys.argv[1])
