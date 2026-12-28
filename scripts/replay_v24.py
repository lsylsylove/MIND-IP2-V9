"""Replay the partial reader replacement from the V21 scores and trained V22 network."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.compare_v24 import apply,V24,R,get,load,metrics,digest
from scripts.unify_v22 import V22,V21,parts,infer,fixed

def replay(split):
    choice=json.loads((V24/'choice.json').read_text())
    assert choice['index']==10 and all(digest(Path(k))==v for k,v in choice['sha'].items())
    src=V21/f'candidate_{split}.npy'
    lock=json.loads((R/'v21_selected/selection.json').read_text())
    assert digest(src)==lock['files'][str(src)]
    scores=np.load(src)
    ctx,p=[load(split,k) for k in ['ctx','ptr']]
    w=np.diff(p)
    dev=split=='test'
    v9,v10,v12=[get(n,split) for n in (9,10,12)]
    hist=np.load(R/'v12/updated_history_delta.npy') if dev else None
    for day in np.unique(ctx[:,2]//86400):
        print('Scoring',day,flush=True)
        qctx,q,pos,x=parts(day)
        pred=infer(x)
        direct,known,_=fixed(x)
        del x
        if dev:np.testing.assert_array_equal(pred,np.load(V22/'pred_15.npy'))
        people=v12[pos]-(v10[pos]+hist[pos] if dev else v10[pos])+.15*known
        cond=v10[pos]-v9[pos]-direct
        d=apply(pred[:,0],people,cond,np.diff(q),choice['cfg'])
        scores[pos]+=d
        print('Updated',day,len(d),np.count_nonzero(d),np.percentile(d[::123],[1,50,99]),flush=True)
        del pred,d,known,direct
    keep=np.repeat(w<=40,w)
    np.testing.assert_array_equal(scores[keep],get(21,split)[keep])
    assert np.isfinite(scores).all()
    if dev:
        val=metrics(p,load('test','labels'),scores).mean(0)
        np.testing.assert_allclose(val,choice['dev'],rtol=0,atol=1.e-10)
        print('Verified',val,flush=True)
    dest=V24/f'candidate_{split}.npy'
    np.save(dest,scores)
    print('Saved',dest,digest(dest),flush=True)
if __name__=='__main__':
    replay('test')
    if '--dev-only' not in sys.argv:replay('official_test')
