"""Recompute selected V15 contributions from checkpoints on raw candidate order."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.select_response_v15 import combine,V14,V15,metrics,load,digest
from scripts.audit_response_v15 import restore,features,pieces
from scripts.support_response_v15 import support,shrink

from scripts.controlled_response_v15 import predict
from scripts.select_v10 import cold_rows
from scripts.route_response_v15 import route

def correction(choice,cold,w,controlled,prior):
    if choice.get('routing')=='majority-unseen':
        assert choice['controlled']==.2 and choice['prior']==.5
        return route(cold,w,controlled,prior)
    assert 'routing' not in choice
    return choice['controlled']*controlled+choice['prior']*prior

def replay(split):
    choice=json.loads((V15/'choice.json').read_text())
    assert all(digest(Path(k))==v for k,v in choice['sha'].items())
    parent=json.loads((V14.parent/'v14_selected/selection.json').read_text())
    src=V14/f'candidate_{split}.npy'
    assert parent['files'][str(src)]==digest(src)
    scores=np.load(src)
    ctx,p=[load(split,k) for k in ['ctx','ptr']]
    w=np.diff(p)
    assert p[-1]==len(scores)
    model=restore()
    cold=cold_rows(load(split,'cand'),p,15)&(w>2)
    print(split,'majority new, >2 candidates',cold.sum(),'of',sum(w>2),flush=True)
    days=ctx[:,2]//86400
    seen=0
    delta=np.zeros_like(scores)
    for day in np.unique(days):
        rows=(days==day)&(w>2)
        x=features(day)
        assert x.shape==(w[rows].sum(),48)
        a=pieces(x,model)
        d=combine(a,w[rows],choice['mode'])
        if 'shrink' in choice:
            s=support(day)
            d=shrink(d,w[rows],s,choice['shrink'])
        d=correction(choice,cold[rows],w[rows],predict(day),d)
        delta[np.repeat(rows,w)]=d
        seen+=len(d)
        print(day,len(d),np.percentile(d[::117],[1,50,99]),flush=True)
        del a,x,d
    assert seen==w[w>2].sum() and np.isfinite(delta).all()
    assert np.all(delta[np.repeat(w<=2,w)]==0)
    if split=='test':
        check=combine(np.load(V15/'parts_15.npy',mmap_mode='r'),w,choice['mode'])
        if 'shrink' in choice:
            check=shrink(check,w,s,choice['shrink'])
        check=correction(choice,cold,w,np.load(V15/'controlled_delta_15.npy'),check)
        np.testing.assert_array_equal(delta,check)
        want=choice['dev']
        got=metrics(p,load(split,'labels'),scores+delta).mean(0)
        np.testing.assert_allclose(got,want,rtol=0,atol=1.e-10)
        print('Verified dev replay',got)
    path=V15/f'candidate_{split}.npy'
    np.save(path,scores+delta)
    print('Saved',path,digest(path),flush=True)

if __name__=='__main__':
    replay('test')
    if '--dev-only' not in sys.argv:replay('official_test')
