"""Check day-14 improvement by cohort and standardize to public hidden list counts."""
import json,sys
from pathlib import Path
from itertools import islice
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.route_offset_v21 import V21,variants,cold14,baseline,load,digest
from scripts.transfer_pairs_v16 import groups,change,metrics,cold_rows

def run():
    cfg=json.loads((V21/'routed_choice.json').read_text())
    assert all(digest(Path(k))==v for k,v in cfg['sha'].items())
    ctx,p,y,w,_,z,_,_=baseline(14)
    rows,cold=cold14()
    np.testing.assert_array_equal(ctx,load('train','ctx')[rows])
    a=np.load(V21/'pred_14.npy',mmap_mode='r')
    update=next(islice(variants(a,w,cold),cfg['index'],None))
    m=metrics(p,y,z+update)
    ref=metrics(p,y,z)
    expected=json.loads((V21/'routed.json').read_text())['14'][cfg['index']]
    np.testing.assert_allclose(m.mean(0),expected['scores'],rtol=0,atol=1.e-10)
    diff=m[:,0]-ref[:,0]
    groups14={}
    for label,subset in [('all',w>2),('3-10',w<=10),('11-40',(w>10)&(w<=40)),('41-80',(w>40)&(w<=80)),('81+',w>80),
                         ('empty',ctx[:,3]==0),('1-5',(ctx[:,3]>0)&(ctx[:,3]<=5)),('6-20',(ctx[:,3]>5)&(ctx[:,3]<=20)),
                         ('21-50',(ctx[:,3]>20)&(ctx[:,3]<=50)),('51+',ctx[:,3]>50)]:
        k=subset&cold
        groups14[label]=change(ctx[k,1],diff[k])
        print(label,k.sum(),groups14[label]['delta'],flush=True)
    hctx,hp,hc=[load('official_test',k) for k in ('ctx','ptr','cand')]
    hw=np.diff(hp)
    hs=(hw>2)&cold_rows(hc,hp,15)
    hd=np.bincount(groups(hw[hs],hctx[hs]),minlength=120)
    ix=groups(w[cold],ctx[cold])
    counts=np.bincount(ix,minlength=120)
    valid=counts>=100
    weights=(hd/np.maximum(1,counts)*valid)[ix]
    shift=dict(public_hidden_cold=int(hs.sum()),supported=int(hd[valid].sum()),fraction=hd[valid].sum()/hd.sum(),
               covered_cells=int(valid.sum()),effective_n=weights.sum()**2/(weights@weights),
               weighted_day14_gain=float(np.average(diff[cold],weights=weights)))
    print(shift,flush=True)
    (V21/'transfer.json').write_text(json.dumps(dict(cold_day14=groups14,standardized=shift),indent=2))
if __name__=='__main__':run()
