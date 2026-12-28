"""Replace only the old V10–12 terms on lists longer than 40. Preserve prior exports."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.unify_v22 import V22,V21,parts,infer,fixed,load,digest,R
from scripts.review_v22 import get,metrics
from scripts.blend_joint_v22 import variants
from itertools import islice

def replay(split):
    cfg=json.loads((V22/'blend_choice.json').read_text())
    assert cfg['index']==11 and all(digest(Path(k))==v for k,v in cfg['sha'].items())
    src=V21/f'candidate_{split}.npy'
    lock=json.loads((R/'v21_selected/selection.json').read_text())
    assert digest(src)==lock['files'][str(src)]
    scores=np.load(src)
    ctx,p=[load(split,k) for k in ['ctx','ptr']]
    w=np.diff(p)
    dev=split=='test'
    a,b=get(9,split),get(12,split)
    hist=np.load(R/'v12/updated_history_delta.npy') if dev else None
    for day in np.unique(ctx[:,2]//86400):
        print('Scoring',day,flush=True)
        qctx,q,pos,x=parts(day)
        pred=infer(x)
        direct,known,_=fixed(x)
        del x
        if dev:
            np.testing.assert_array_equal(pred,np.load(V22/'pred_15.npy'))
            np.testing.assert_array_equal(direct,np.load(V22/'fixed_15.npy')[:,0])
        old=(b[pos]-(a[pos]+hist[pos] if dev else a[pos]))-direct+.15*known
        d=next(islice(variants(pred,old,np.diff(q)),cfg['index'],None))
        scores[pos]+=d
        print('Updated',day,len(d),np.count_nonzero(d),np.percentile(d[::123],[1,50,99]),flush=True)
        del pred,d,known,direct
    keep=np.repeat(w<=40,w)
    np.testing.assert_array_equal(scores[keep],get(21,split)[keep])
    assert np.isfinite(scores).all()
    if dev:
        val=metrics(p,load('test','labels'),scores).mean(0)
        np.testing.assert_allclose(val,cfg['dev'],rtol=0,atol=1.e-10)
        print('Verified',val,flush=True)
    dest=V22/f'candidate_{split}.npy'
    np.save(dest,scores)
    print('Saved',dest,digest(dest),flush=True)
if __name__=='__main__':
    replay('test')
    if '--dev-only' not in sys.argv:replay('official_test')
