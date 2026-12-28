"""Separate history effects, audience changes and routing effects from official measurements."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.review_v22 import V22,get,reroute,load,metrics,change,R
from scripts.compare_v24 import V24,apply
from scripts.check_v26 import V26,reference,refresh
from scripts.select_v10 import cold_rows
from scripts.transfer_pairs_v16 import groups

def report():
    p,y,ctx=[load('test',k) for k in ('ptr','labels','ctx')]
    w=np.diff(p)
    mask=np.repeat(w>2,w)
    reader=np.load(V22/'pred_15.npy',mmap_mode='r')[:,0]
    direct,known,_=np.load(V22/'fixed_15.npy',mmap_mode='r').T
    cfg=json.loads((V24/'choice.json').read_text())['cfg']
    history=np.load(R/'v12/updated_history_delta.npy')
    chosen=json.loads((V26/'choice.json').read_text())
    assert chosen['index']==8
    delta=.75*np.load(V26/'pred_15.npy',mmap_mode='r')[:,2]
    result={}
    for name,s in reroute():
        z=s[21].copy()
        people=s[12][mask]-s[10][mask]+.15*known
        cond=s[10][mask]-s[9][mask]-direct
        z[mask]+=apply(reader,people,cond,w[w>2],cfg)
        if name=='actual':np.testing.assert_array_equal(z,get(24))
        old=metrics(p,y,z)
        z[mask]+=delta
        if name=='actual':np.testing.assert_array_equal(z,get(26))
        before=metrics(p,y,s[9])
        after=metrics(p,y,z)
        result[name]=dict(v9=before.mean(0).tolist(),v24=old.mean(0).tolist(),v26=after.mean(0).tolist(),
                       vs_v24=change(ctx[:,1],after[:,0]-old[:,0]),vs_v9=change(ctx[:,1],after[:,0]-before[:,0]))
        print(name,'v9 v24 v26',before[:,0].mean(),old[:,0].mean(),after[:,0].mean(),flush=True)
        if name=='actual':
            train=load('train','ctx')
            counts=np.bincount(train[:,1],minlength=int(ctx[:,1].max())+1)[ctx[:,1]]
            diff=after[:,0]-old[:,0]
            result['coverage']={}
            for label,subset in [('no_train',counts==0),('one',counts==1),('two_five',(counts>1)&(counts<=5)),('six_plus',counts>5),
                                 ('3-10',(w>2)&(w<=10)),('11-40',(w>10)&(w<=40)),('41-80',(w>40)&(w<=80)),('81+',w>80)]:
                k=subset&(w>2)
                result['coverage'][label]=change(ctx[k,1],diff[k])
                print(label,k.sum(),diff[k].mean(),flush=True)
            assert not diff[(w<=2)|(counts==0)].any()
            result['half_hour']=change(ctx[:,2]//1800,diff)
            nohist=metrics(p,y,z-history)
            result['vs_v9_without_refresh']=change(ctx[:,1],nohist[:,0]-metrics(p,y,get(9))[:,0])
    ctx,p,y,w,cold,z=reference(14)
    z=refresh(z)
    m=metrics(p,y,z)
    gain=metrics(p,y,z+.75*np.load(V26/'pred_14.npy',mmap_mode='r')[:,2])[:,0]-m[:,0]
    hctx,hp,hc=[load('official_test',k) for k in ('ctx','ptr','cand')]
    hw=np.diff(hp)
    use=cold_rows(hc,hp,15)&(hw>2)
    ids=groups(w[cold],ctx[cold])
    support=np.bincount(ids,minlength=120)
    target=np.bincount(groups(hw[use],hctx[use]),minlength=120)
    valid=support>=100
    weights=(target/np.maximum(1,support)*valid)[ids]
    result['day14']=dict(majority_new=change(ctx[cold,1],gain[cold]),weighted_delta=float(np.average(gain[cold],weights=weights)),
                         covered=int(target[valid].sum()),total=int(target.sum()),time_ci=change(ctx[cold,2]//1800,gain[cold]))
    print('Day 14',result['day14'],flush=True)
    (V26/'diagnostics.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':report()
