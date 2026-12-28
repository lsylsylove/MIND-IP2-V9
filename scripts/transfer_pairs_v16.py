"""Evaluate the frozen V16 policy by reader cohort and public test mix, without test clicks."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.rank_pairs_v16 import reference,V15,V16,load
from scripts.metrics_v10 import metrics
from scripts.compare_transfer import change
from scripts.select_v10 import cold_rows

def groups(w,ctx):
    width=np.searchsorted([5,10,20,40,80],w)
    hist=np.searchsorted([0,5,20,50],ctx[:,3])
    return (width*5+hist)*4+(ctx[:,2]%86400)//21600

def transfer():
    cfg=json.loads((V16/'choice.json').read_text())
    assert cfg['index']==6
    hctx,hp,hc=[load('official_test',k) for k in ('ctx','ptr','cand')]
    hw=np.diff(hp)
    hs=(hw>2)&cold_rows(hc,hp,15)
    hd=np.bincount(groups(hw[hs],hctx[hs]),minlength=120)
    ctx,p,y,w,cold,z,d=reference(14)
    score=np.load(V16/'pred_14.npy',mmap_mode='r')[:,1]
    adj=np.where(np.repeat((w<=40)|cold,w),.4*score,0.)
    m=metrics(p,y,z+adj)
    old=metrics(p,y,z)
    original=metrics(p,y,np.load(V15.parent/'v13/holdout/base14.npy')+.25*np.load(V15.parent/'v14/net_delta14.npy'))
    np.testing.assert_allclose(m.mean(0),json.loads((V16/'center.json').read_text())['14'][6]['scores'],rtol=0,atol=1.e-10)
    diff=m[:,0]-old[:,0]
    joint=m[:,0]-original[:,0]
    rows={}
    for label,subset in [('all',w>2),('3-10',w<=10),('11-40',(w>10)&(w<=40)),('41-80',(w>40)&(w<=80)),('81+',w>80),
                         ('empty',ctx[:,3]==0),('1-5',(ctx[:,3]>0)&(ctx[:,3]<=5)),('6-20',(ctx[:,3]>5)&(ctx[:,3]<=20)),
                         ('21-50',(ctx[:,3]>20)&(ctx[:,3]<=50)),('51+',ctx[:,3]>50)]:
        k=subset&cold
        rows[label]=dict(v16=change(ctx[k,1],diff[k]),both=change(ctx[k,1],joint[k]),auc=m[k,0].mean())
        print(label,int(k.sum()),'AUC',round(rows[label]['auc'],6),'V16, combined',round(diff[k].mean(),7),round(joint[k].mean(),7),flush=True)
    ix=groups(w[cold],ctx[cold])
    counts=np.bincount(ix,minlength=120)
    valid=counts>=100
    weights=(hd/np.maximum(1,counts)*valid)[ix]
    shift=dict(public_hidden_cold=int(hs.sum()),supported=int(hd[valid].sum()),fraction=hd[valid].sum()/hd.sum(),
               covered_cells=int(valid.sum()),effective_n=weights.sum()**2/(weights@weights),
               v16=float(np.average(diff[cold],weights=weights)),both=float(np.average(joint[cold],weights=weights)))
    print(shift,flush=True)
    (V16/'transfer.json').write_text(json.dumps(dict(cold_day14=rows,standardized=shift),indent=2))
if __name__=='__main__':transfer()
