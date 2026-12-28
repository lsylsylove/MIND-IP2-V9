"""Replay the validated V21 residual on each date in original file order."""
import sys,json
from itertools import islice
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.route_offset_v21 import V21,V16,load,digest,variants
from scripts.train_offset_v21 import predict
from scripts.select_v10 import cold_rows
from scripts.metrics_v10 import metrics

def replay(split):
    cfg=json.loads((V21/'routed_choice.json').read_text())
    assert all(digest(Path(k))==v for k,v in cfg['sha'].items())
    parent=json.loads((V16.parent/'v16_selected/selection.json').read_text())
    src=V16/f'candidate_{split}.npy'
    assert parent['files'][str(src)]==digest(src)
    scores=np.load(src)
    ctx,p,c=[load(split,k) for k in ['ctx','ptr','cand']]
    w=np.diff(p)
    assert len(scores)==len(c)==p[-1]
    days=ctx[:,2]//86400
    cold=cold_rows(c,p,15)&(w>2)
    delta=np.zeros_like(scores)
    for day in np.unique(days):
        rows=(days==day)&(w>2)
        mask=np.repeat(rows,w)
        pred=predict(day,w[rows])
        if split=='test':
            np.testing.assert_array_equal(pred,np.load(V21/'pred_15.npy',mmap_mode='r')[mask])
        d=next(islice(variants(pred,w[rows],cold[rows]),cfg['index'],None))
        delta[mask]=d
        print('Verified inputs',day,len(d),cold[rows].sum(),np.percentile(d[::113],[1,50,99]),flush=True)
        del d,pred
    assert np.isfinite(delta).all() and not delta[np.repeat(w<=2,w)].any()
    scores+=delta
    if split=='test':
        m=metrics(p,load(split,'labels'),scores).mean(0)
        np.testing.assert_allclose(m,cfg['dev'],rtol=0,atol=1.e-10)
        print('Dev parity',m)
    target=V21/f'candidate_{split}.npy'
    np.save(target,scores)
    print('Saved',target,digest(target),flush=True)
if __name__=='__main__':
    replay('test')
    if '--dev-only' not in sys.argv:replay('official_test')
