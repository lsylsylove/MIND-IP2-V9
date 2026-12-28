"""Use frozen early co-click factors in the chronological reader-response estimator."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.collaborative_v11 import CACHE,V11,ROOT,DATA,load,digest
from scripts.reader_response_v9 import response,corpus,priors

def build(hidden=False):
    splits=['train','test']+(['official_test'] if hidden else [])
    ctx,p,c=corpus(splits)
    early=json.loads((ROOT/'early.json').read_text())
    assert early['sha256']==digest(ROOT/'early.npy') and not early['ip2'] and early['last_day']==11
    spec=json.loads((V11/'spectral.json').read_text())
    assert spec['last_day']==11 and digest(V11/'spectral.npz')==spec['sha256']
    assert spec['code']==digest(Path('scripts/collaborative_v11.py'))
    prev=np.load(DATA/'transitions/previous.npy')[:len(ctx)]
    off=np.load(DATA/'transitions/offsets.npy')[:len(ctx)+1]
    prob=np.load(ROOT/'structural/pred.npy',mmap_mode='r')[:off[-1]]
    neural=np.concatenate([np.load(ROOT/'early.npy')]+[priors(s)[0] for s in splits[1:]])
    profiles=np.concatenate([np.load(CACHE/f'profiles_{s}.npy',mmap_mode='r') for s in splits])
    rows=np.flatnonzero((ctx[:,2]//86400>=(15 if hidden else 14))&(np.diff(p)>2))
    print('Generating',len(rows),'impressions',len(c),'candidates',flush=True)
    z=response(ctx,p,c,prev,off,prob,neural,profiles,rows)
    ptr=np.r_[0,np.diff(p)[rows].cumsum()]
    days=ctx[rows,2]//86400
    for day in np.unique(days):
        ix=np.flatnonzero(days==day)
        path=CACHE/f'collab_{day}.npy'
        w=np.diff(ptr)[ix]
        loc=np.r_[0,w.cumsum()]
        shape=(int(loc[-1]),18)
        exists=path.exists()
        if exists:
            out=np.load(path,mmap_mode='r')
            assert out.shape==shape
        else:
            out=np.lib.format.open_memmap(path.with_suffix('.partial.npy'),mode='w+',dtype='f2',shape=shape)
        for i in range(0,len(ix),18000):
            r=ix[i:i+18000]
            idx=np.repeat(ptr[r]-loc[i:i+len(r)],w[i:i+len(r)])+np.arange(loc[i],loc[i+len(r)])
            a=z[idx].astype('f2')
            if not np.isfinite(a).all():raise ValueError('Nonfinite response')
            sl=slice(loc[i],loc[i+len(r)])
            if exists:np.testing.assert_array_equal(out[sl],a)
            else:out[sl]=a
        if not exists:
            out.flush()
            path.with_suffix('.partial.npy').replace(path)
        print('Verified' if exists else 'Built',day,shape,flush=True)
if __name__=='__main__':build('--hidden' in sys.argv)
