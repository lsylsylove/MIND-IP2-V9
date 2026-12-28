"""Use the controlled correction on majority-new pages and shrinkage alone elsewhere."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.support_response_v15 import *
from scripts.controlled_response_v15 import SEEDS

def route(cold,w,controlled,prior):
    if controlled.shape!=prior.shape or len(prior)!=w.sum() or cold.shape!=w.shape:
        raise ValueError('Inconsistent page routing')
    return np.where(np.repeat(cold,w),.2*controlled+.5*prior,prior)

def check():
    res={}
    for day in (15,14):
        ctx,p,y,c,w,cold,base=data(day)
        a=np.load(V15/f'parts_{day}.npy',mmap_mode='r')
        d=np.load(V15/f'controlled_delta_{day}.npy')
        prior=shrink(combine(a,w,3),w,support(day),5.)
        pred=route(cold,w,d,prior)
        res[str(day)]=measure(str(day),ctx,p,y,w,cold,base,[pred])[0]
        if day==15:
            res['original']=measure('original',ctx,p,y,w,cold,unrefreshed(w,cold),[pred])[0]
        else:
            from scripts.bench_v13 import reference
            b=reference(14)
            z=b.base+.25*np.load(V14/'net_delta14.npy')[b.mask]
            np.testing.assert_array_equal(ctx,b.ctx)
            res['late']=measure('late',ctx[b.val],b.ptr,b.labels,w[b.val],cold[b.val],z,[pred[b.mask]])[0]
    (V15/'route.json').write_text(json.dumps(res,indent=2))
    old=json.loads((V15/'controlled.json').read_text())
    for t in ['14','15','original']:
        r=res[t]
        if min(r['gains']+[r['all']['ci95'][0],r['wide']['delta'],r['cold']['delta']])<=0:return
        assert r['cold']==old[t][3]['cold']
    if res['late']['all']['delta']<=0:return
    if min(res[t]['all']['ci95'][0] for t in ['14','15','original'])<=min(old[t][3]['all']['ci95'][0] for t in ['14','15','original']):return
    choice=json.loads((V15/'choice.json').read_text())
    assert choice['index']==3 and choice['controlled']==.2 and choice['prior']==.5
    choice.update(routing='majority-unseen',dev=res['15']['scores'])
    for path in [V15/'route.json',Path(__file__)]:choice['sha'][str(path)]=digest(path)
    (V15/'choice.json').write_text(json.dumps(choice,indent=2))
    print('Selected adaptive route',choice['dev'])
if __name__=='__main__':check()
