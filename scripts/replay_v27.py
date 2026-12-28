"""Confirm the V27 dev prediction and then replay the same frozen policy by test date."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.compare_v27 import V27,V26,digest,SCALES as ALPHA
from scripts.metrics_v10 import metrics
from scripts.fit_style_v27 import predict,query,load

def replay(split):
    cfg=json.loads((V27/'choice.json').read_text())
    assert all(digest(Path(k))==v for k,v in cfg['sha'].items())
    parent=json.loads((V26.parent/'v26_selected/selection.json').read_text())
    src=V26/f'candidate_{split}.npy'
    assert digest(src)==parent['files'][str(src)]
    ctx,p=load(split,'ctx'),load(split,'ptr')
    scores=np.load(src)
    assert len(scores)==p[-1] and cfg['column']==cfg['index']//3 and cfg['alpha']==ALPHA[cfg['index']%3]
    w=np.diff(p)
    n=0
    for day in np.unique(ctx[:,2]//86400):
        print('Replaying',day,flush=True)
        s,r,width,pos=query(day)
        assert s==split
        raw=predict(day)
        if split=='test':
            np.testing.assert_array_equal(raw,np.load(V27/'pred_15.npy',mmap_mode='r'))
        d=cfg['alpha']*raw[:,cfg['column']]
        scores[pos]+=d
        n+=len(pos)
        print('Updated',day,len(r),len(pos),np.percentile(d[::73],[1,50,99]),flush=True)
        del raw,d
    assert n==w[w>2].sum() and np.isfinite(scores).all()
    keep=np.repeat(w<=2,w)
    np.testing.assert_array_equal(scores[keep],np.load(src,mmap_mode='r')[keep])
    if split=='test':
        m=metrics(p,load(split,'labels'),scores).mean(0)
        np.testing.assert_allclose(m,cfg['dev'],atol=1.e-10,rtol=0)
        print('Dev parity',m,flush=True)
    path=V27/f'candidate_{split}.npy'
    np.save(path,scores)
    print('Saved',path,digest(path),flush=True)
if __name__=='__main__':
    replay('test')
    if '--dev-only' not in sys.argv:replay('official_test')
