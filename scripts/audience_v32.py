"""Interest in each item among previous readers of the identical unordered offer."""
from pathlib import Path
import numpy as np
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.exact_slate_v32 import frames,V32,load
from scripts.pair_interest import preceding_mean
from scripts.compare_v28 import baseline
from scripts.review_v22 import metrics,change,get
from scripts.train_interest_v25 import offset,query
from scripts.refit_v26 import V26

def aggregate(ctx,key,w,pos,split,rows,cols=10):
    size=pos.shape[1]
    valid=np.arange(size)[None,:]<w[:,None]
    aff=load(split,'affinity')[pos,:4].astype('f')
    raw=load(split,'exposure')[pos,14].astype('f')
    a=np.concatenate([aff,raw[:,:,None]],axis=2)
    a*=valid[:,:,None]
    centered=a-a.sum(1,keepdims=True)/w[:,None,None]
    centered*=valid[:,:,None]
    return centered.astype('f')

def prepare():
    ctx,w,key,n,ids,pos,ix=frames(['train','test'])
    day=ctx[:,2]//86400
    parts=[]
    for split,k in [('train',day<15),('test',day==15)]:
        parts.append(aggregate(ctx[k],key[k],w[k],pos[k],split,ix[k]))
    x=np.concatenate(parts)
    valid=np.arange(10)[None,:]<w[:,None]
    sd=x[(day<=11)[:,None]&valid].std(0).clip(.01)
    x=np.clip(x/sd,-5,5)
    raw=preceding_mean(key,ctx[:,2],x.reshape(len(w),-1),20).reshape(x.shape)
    assert abs(raw[n==0]).max()==0
    print('Exposure support',len(ctx),sd,flush=True)
    np.savez(V32/'prior.npz',rows=ix,day=day,w=w,n=n,keys=key,sd=sd,
             pos=pos,raw=raw,x=x)
    return day,ix,w,n,key,pos,raw

def measure():
    day,ix,w,n,key,pos,x=prepare()
    grid={}
    for d in [14,15]:
        use=day==d
        ctx,p,y,width,cold,z,late=baseline(d)
        if d==14:
            split='train'
            _,r,_,_=query(d)
            r0=np.searchsorted(r,ix[use])
            np.testing.assert_array_equal(r[r0],ix[use])
        else:
            split='test'
            r0=ix[use]
        src=load(split,'ptr')
        rank=pos[use]-src[ix[use],None]
        valid=np.arange(10)[None,:]<w[use,None]
        dst=(p[r0,None]+rank)[valid]
        np.testing.assert_array_equal(np.sort(dst),np.flatnonzero(np.repeat((width>=3)&(width<=10),width)))
        keep=np.isin(np.arange(len(ctx)),r0)
        q=np.r_[0,w[use].cumsum()]
        ctrl=z[dst]
        labels=y[dst]
        old=metrics(q,labels,ctrl)
        np.testing.assert_allclose(old[:,0],metrics(p,y,z)[keep,0],rtol=0,atol=1e-9)
        raw=x[use][valid]
        f=(2*raw[:,0]+raw[:,1]+raw[:,2])/4.
        res=[]
        for k,var in enumerate([f,raw[:,0],raw[:,1],raw[:,2],raw[:,3],raw[:,4]]):
            for alpha in [.1,.3,.75,-.3]:
                m=metrics(q,labels,ctrl+alpha*var)
                delta=m[:,0]-old[:,0]
                info=dict(k=k,alpha=alpha,all=change(ctx[r0,1],delta),group=change(key[use],delta),
                          gains=(m-old).mean(0).tolist())
                res.append(info)
                if k==0 or alpha==.3:print(d,k,alpha,round(delta.mean(),6),np.round(info['group']['ci95'],6),flush=True)
        grid[str(d)]=res
    (V32/'probe.json').write_text(json.dumps(grid,indent=2))
if __name__=='__main__':measure()
