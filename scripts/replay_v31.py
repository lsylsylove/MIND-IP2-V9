"""Replay the low-count pair policy and pin every prediction outside its scope."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.consensus_v31 import consensus,V31,V29,get,load,digest,ROOT,WARM,V14,support,metrics
from scripts.pair_interest import load_rows
from scripts.select_v8 import pairs
from scripts.cache_mind import OUT

def data(hidden):
    prev=dict(np.load(V29/'review.npz'))
    # Discard labeled evaluation fields. Only earlier display statistics enter the margins.
    keys=['ctx','key','prior','n','returns','signed','raw','base']
    data={k:prev[k] for k in keys}
    if hidden:
        split='official_test'
        ctx,h,c,y,pos=load_rows(OUT,split)
        key=c[:,0].astype('int64')*1000000+c[:,1]
        info=json.loads((V14/'early_official_test.json').read_text())
        assert info['last_day']==11 and not info['ip2'] and info['checkpoint_sha256']==digest(WARM/'best.pth')
        assert info['sha256']==digest(V14/'early_official_test.npy')
        prior=np.load(V14/'early_official_test.npy',mmap_mode='r')[pos]
        base=get(27,split)
        idx,old,rep,omit=pairs(split,get(7,split))
        np.testing.assert_array_equal(idx,pos)
        margin=old+rep+omit
        active=margin!=0
        signs=np.sign(base[pos[active,0]]-base[pos[active,1]])
        np.testing.assert_array_equal(np.sign(margin[active]),signs)
        with np.load(ROOT/'pair_official_test.npz') as f:
            raw,count=f['raw'],f['count']
        signed=np.where(count>0,np.rint(old*(count+10.)-10*np.clip(raw,-1.5,1.5)),0.)
        valid=count>0
        np.testing.assert_allclose(old[valid],(signed[valid]+10*np.clip(raw[valid],-1.5,1.5))/(count[valid]+10.),atol=1e-10,rtol=0)
        extra=dict(ctx=ctx,key=key,prior=prior[:,0]-prior[:,1],returns=count,signed=signed,raw=raw,base=margin)
        for k,v in extra.items():data[k]=np.concatenate([data[k],v])
        data['n']=support(data['key'],data['ctx'][:,2])
        np.testing.assert_array_equal(data['n'][:len(prev['n'])],prev['n'])
        mask=data['ctx'][:,2]//86400>15
    else:
        split='test'
        mask=data['ctx'][:,2]//86400==15
        pos=prev['pos'][mask]
    return data,mask,pos,split

def run():
    cfg=json.loads((V31/'choice.json').read_text())
    assert all(digest(Path(k))==v for k,v in cfg['sha'].items())
    parent=json.loads((V31.parent/'v27_selected/selection.json').read_text())
    report={}
    for hidden in (False,True):
        d,mask,pos,split=data(hidden)
        src=V31.parent/f'v27/candidate_{split}.npy'
        assert digest(src)==parent['files'][str(src)]
        p=load(split,'ptr')
        cand=load(split,'cand')
        ix=np.flatnonzero(np.diff(p)==2)
        np.testing.assert_array_equal(np.sort(pos,1),p[ix,None]+np.arange(2))
        np.testing.assert_array_equal(d['key'][mask],cand[pos[:,0]].astype('int64')*1000000+cand[pos[:,1]])
        np.testing.assert_array_equal(d['ctx'][mask],load(split,'ctx')[ix])
        z=consensus(d,cfg['first'],cfg['second'])
        if not hidden:prefix=z.copy()
        else:np.testing.assert_array_equal(z[:len(prefix)],prefix)
        z=z[mask]
        eligible=d['n'][mask]<50
        assert not z[~eligible].any()
        baseline=get(27,split)
        out=baseline.copy()
        prev=baseline[pos]
        wins=(prev[:,0]>prev[:,1])|((prev[:,0]==prev[:,1])&(pos[:,0]<pos[:,1]))
        flip=(z!=0)&(wins!=(z>0))
        r=pos[flip]
        out[r[:,0]]=z[flip]
        out[r[:,1]]=-z[flip]
        keep=np.ones(len(out),bool)
        keep[r.ravel()]=False
        np.testing.assert_array_equal(out[keep],baseline[keep])
        assert np.isfinite(out).all()
        changed=ix[flip]
        np.save(V31/f'changed_{split}.npy',changed)
        np.save(V31/f'candidate_{split}.npy',out)
        report[split]=dict(pairs=len(ix),eligible=int(eligible.sum()),agreed=int((z!=0).sum()),flips=int(flip.sum()),
                           by_day=np.bincount(d['ctx'][mask,2][flip]//86400).tolist())
        if not hidden:
            chk=json.loads((V31/'checks.json').read_text())['days']['15']
            y=load(split,'labels')
            scores=metrics(p,y,out)
            old=metrics(p,y,baseline)
            np.testing.assert_allclose(scores[ix,0].mean(),chk['score'],rtol=0,atol=1.e-10)
            assert len(changed)==chk['flips'] and (scores[:,0]-old[:,0]).sum()==chk['net']
            np.testing.assert_array_equal(scores[np.diff(p)!=2],old[np.diff(p)!=2])
            assert (scores.mean(0)>old.mean(0)).all()
            report[split]['dev']=scores.mean(0).tolist()
        print(split,report[split],flush=True)
    (V31/'replay.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':run()
