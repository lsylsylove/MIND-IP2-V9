"""Replay frozen V14 session models against the V12 ensemble, preserving pairs."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.rank_session_v14 import V14,predict,load,digest,metrics

def restore(seed):
    d=torch.load(V14/f'session_net{seed}.pt',map_location='cuda',weights_only=True)
    assert d['seed']==seed
    m=nn.Sequential(nn.Linear(48,128),nn.SiLU(),nn.Dropout(.2),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1)).cuda()
    m.load_state_dict(d['model'])
    return m.eval(),d['scale']

def run(split):
    torch.set_float32_matmul_precision('high')
    models=[restore(s) for s in [1427,9137]]
    dev=split=='test'
    tag='recheck' if dev else 'official_test'
    z=np.load(V14.parent/'v12_selected'/tag/'scores.npy')
    ctx,p=[load(split,k) for k in ('ctx','ptr')]
    w=np.diff(p)
    days=ctx[:,2]//86400
    delta=np.zeros_like(z)
    assert len(z)==p[-1]
    for day in np.unique(days):
        path=V14/f'session_{day}.npy'
        info=json.loads(path.with_suffix('.json').read_text())
        assert info['sha256']==digest(path) and info['cpp']==digest(Path('src/session_v14.cpp'))
        x=np.load(path,mmap_mode='r')
        rows=(days==day)&(w>=2)
        assert x.shape==(w[rows].sum(),48)
        pred=predict(models,x)
        delta[np.repeat(rows,w)]=pred
        print(day,len(pred),flush=True)
    delta[np.repeat(w<=2,w)]=0
    assert np.isfinite(delta).all()
    if dev:
        np.testing.assert_array_equal(delta,np.load(V14/'net_delta15.npy'))
    updated=z+.25*delta
    if dev:
        result=metrics(p,load(split,'labels'),updated).mean(0)
        print(result,flush=True)
        assert abs(result[0]-.8061171168821345)<1.e-10
    path=V14/f'candidate_{split}.npy'
    np.save(path,updated)
    print('Verified',split,len(z),digest(path),flush=True)

if __name__=='__main__':
    run('test')
    run('official_test')
