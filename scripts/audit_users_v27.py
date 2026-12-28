"""Compare the chosen rule and randomized identities at its actual scale."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.fit_style_v27 import predict,V27,load
from scripts.compare_v27 import control,metrics,change,get
from scripts.transfer_pairs_v16 import groups
from scripts.select_v10 import cold_rows

def test():
    sel=json.loads((V27/'choice.json').read_text())
    out={}
    tc,tp,ta=[load('official_test',k) for k in ('ctx','ptr','cand')]
    tw=np.diff(tp)
    target=cold_rows(ta,tp,15)&(tw>2)
    count=np.bincount(groups(tw[target],tc[target]),minlength=120)
    train=load('train','ctx')
    prior=np.bincount(train[:,1],minlength=tc[:,1].max()+1)
    skip=(prior[tc[:,1]]==0)|(tw<=2)
    ix=np.repeat(skip,tw)
    np.testing.assert_array_equal(get(26,'official_test')[ix],get(27,'official_test')[ix])
    out['unchanged']=dict(impressions=int(skip.sum()),candidates=int(ix.sum()))
    for day in [14,15]:
        ctx,p,y,w,cold,z=control(day)
        n=np.bincount(train[train[:,2]//86400<=(12 if day==14 else 14),1],minlength=ctx[:,1].max()+1)[ctx[:,1]]
        m=metrics(p,y,z)
        active=np.repeat(w>2,w)
        def apply(a):
            b=z.copy()
            b[active]+=sel['alpha']*a[:,sel['column']]
            return metrics(p,y,b)
        real=apply(np.load(V27/f'pred_{day}.npy',mmap_mode='r'))
        sham=apply(predict(day,shuffle=True))
        gain=real[:,0]-m[:,0]
        assert not gain[(n==0)|(w<=2)].any()
        result={'shuffle':change(ctx[:,1],sham[:,0]-m[:,0]),'vs_shuffled':change(ctx[:,1],real[:,0]-sham[:,0]),
                'time':change(ctx[:,2]//1800,gain)}
        if day==14:
            group=groups(w[cold],ctx[cold])
            hist=np.bincount(group,minlength=120)
            weights=(count/(hist.clip(min=1))*(hist>=100))[group]
            result['weighted_delta']=float(np.average(gain[cold],weights=weights))
        else:np.testing.assert_allclose(real.mean(0),sel['dev'],rtol=0,atol=1e-10)
        for name,s in [('zero',n==0),('one',n==1),('2-5',(n>=2)&(n<=5)),('6+',n>5)]:
            selrows=s&(w>2)
            result[name]=change(ctx[selrows,1],gain[selrows])
        out[str(day)]=result
        print(day,{k:v['delta'] if isinstance(v,dict) else v for k,v in result.items()},flush=True)
    (V27/'coverage.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':test()
