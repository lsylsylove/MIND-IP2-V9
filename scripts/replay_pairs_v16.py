"""Reconstruct per-day V16 scores from saved weights, with dev parity checks."""
import json,sys
from pathlib import Path
import numpy as np
from itertools import islice
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.center_response_v16 import center,variants,V15,V16,load,digest
from scripts.rank_pairs_v16 import predict,inputs,tensor
import torch
from scripts.metrics_v10 import metrics
from scripts.select_v10 import cold_rows

@torch.inference_mode()
def linear(day):
    ck=torch.load(V16/'pairs.pt',map_location='cuda',weights_only=True)
    assert ck['source']==digest(Path('scripts/rank_pairs_v16.py'))
    x=inputs(day)
    pred=np.empty(len(x),dtype='f')
    for i in range(0,len(x),250000):
        sl=slice(i,i+250000)
        a=(tensor(x[sl]).float()/ck['scale']).clamp(-6,6)
        a.reshape(-1,4,8)[:,:,5:]=0
        pred[sl]=((a@ck['coef'][97:])/ck['coef'][0]).clamp(-.5,.5).cpu().numpy()
    return pred

def replay(split):
    choice=json.loads((V16/'choice.json').read_text())
    assert all(digest(Path(k))==v for k,v in choice['sha'].items())
    parent=json.loads((V15.parent/'v15_selected/selection.json').read_text())
    src=V15/f'candidate_{split}.npy'
    assert parent['files'][str(src)]==digest(src)
    scores=np.load(src)
    ctx,p,c=[load(split,k) for k in ['ctx','ptr','cand']]
    w=np.diff(p)
    days=ctx[:,2]//86400
    cold=cold_rows(c,p,15)&(w>2)
    delta=np.zeros_like(scores)
    assert len(scores)==len(c)==p[-1]
    for day in np.unique(days):
        rows=(days==day)&(w>2)
        mask=np.repeat(rows,w)
        q=np.r_[0,w[rows].cumsum()]
        if choice['index']==6:
            pred=linear(day)
            assert len(pred)==q[-1]
            d=np.where(np.repeat((w[rows]<=40)|cold[rows],w[rows]),.4*pred,0.)
            if split=='test':
                raw=np.load(V16/'pred_15.npy',mmap_mode='r')[mask]
                np.testing.assert_array_equal(raw[:,1],pred)
                a=np.load(V16/'center_15.npy',mmap_mode='r')[mask]
                np.testing.assert_array_equal(next(islice(variants(raw,a,w[rows],cold[rows]),6,None)),d)
            delta[mask]=d
            print(day,len(d),np.percentile(d[::113],[1,50,99]),flush=True)
            continue
        raw=predict(day)
        assert raw.shape==(q[-1],4)
        a=center(ctx[rows],q,c[mask],raw)
        idx=choice['index']
        d=next(islice(variants(raw,a,w[rows],cold[rows]),idx,None))
        if split=='test':
            np.testing.assert_array_equal(raw,np.load(V16/'pred_15.npy',mmap_mode='r')[mask])
            np.testing.assert_array_equal(a,np.load(V16/'center_15.npy',mmap_mode='r')[mask])
        delta[mask]=d
        print(day,len(d),np.percentile(d[::113],[1,50,99]),flush=True)
        del raw,a,d
    assert np.isfinite(delta).all() and (delta[np.repeat(w<=2,w)]==0).all()
    if split=='test':
        got=metrics(p,load(split,'labels'),scores+delta).mean(0)
        np.testing.assert_allclose(got,choice['dev'],rtol=0,atol=1.e-10)
        print('Verified',got,flush=True)
    path=V16/f'candidate_{split}.npy'
    np.save(path,scores+delta)
    print('Saved',path,digest(path),flush=True)
if __name__=='__main__':
    replay('test')
    if '--dev-only' not in sys.argv:replay('official_test')
