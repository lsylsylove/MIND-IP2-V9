"""Build earlier reader features for the missing Nov 13 out-of-time split."""
from pathlib import Path
import numpy as np
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.features_v21 import prefix
from scripts.day13_v21 import selection,load,digest
from scripts.past_clicks_v9 import features as known
from scripts.build_v11 import CACHE,response
from scripts.review_v22 import R,V22
STORE=CACHE.parent/'cache_v22'

def store(name,arr):
    assert np.isfinite(arr).all()
    path=STORE/(name+'.npy')
    np.save(path,arr)
    print('Saved',path,arr.shape,flush=True)
    path.with_suffix('.json').write_text(json.dumps(dict(source=digest(Path(__file__)),sha=digest(path))))

def build():
    STORE.mkdir(exist_ok=True)
    rows,q,_=selection(13)
    print('Building earlier labeled choices',len(rows),flush=True)
    store('known',known('train',rows,12,np.load(R/'v9/basis.npy')))
    arrays,r,_,ptr=prefix()
    ctx,p,c,prev,off,prob,z=arrays
    np.testing.assert_array_equal(q,ptr)
    keep=load('train','ctx')[:,2]//86400<=13
    prof=np.load(CACHE/'profiles_train.npy',mmap_mode='r')[keep]
    print('Building collaborative',len(prof),flush=True)
    store('collab',response(*arrays,prof,r).astype('f2'))
    del prof
    src=R/'v12/people_12.npy'
    assert digest(src)==json.loads(src.with_suffix('.json').read_text())['sha256']
    people=np.load(src,mmap_mode='r')
    prof=np.zeros((len(ctx),160),'f')
    day=ctx[:,2]//86400
    ok=(day>12)&(ctx[:,1]<len(people))
    prof[ok]=people[ctx[ok,1]]
    used=(prev>=0)&(day[prev]>12)
    prev[~used]=-1
    prob=prob[np.repeat(used,np.diff(off))]
    off=np.r_[0,np.cumsum(np.diff(off)*used)]
    print('Building user choice',used.sum(),flush=True)
    store('personal',response(ctx,p,c,prev,off,prob,z,prof,r).astype('f2'))
if __name__=='__main__':build()
