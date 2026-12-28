"""A table of completed return events. No click labels are read by this builder."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.posterior_v13 import blocks,inputs,digest,V13,ROOT
from scripts.hazard_v20 import WARM,V14
from scripts.day13_v21 import load
V23=ROOT.parent/'v23'
STORE=Path('/opt/mind-ip2-storage/cache_v23')
STRIDE=1<<24

def build(hidden=False):
    STORE.mkdir(parents=True,exist_ok=True)
    frame=inputs(hidden)
    ctx,p,c,prev,off,obs=frame
    match=V13/('matches_all.npy' if hidden else 'matches.npy')
    info=json.loads(match.with_suffix('.json').read_text())
    assert digest(match)==info['sha256'] and digest(Path('src/retention_v13.cpp'))==info['cpp']
    matches=np.load(match,mmap_mode='r')
    ref=json.loads((ROOT/'early.json').read_text())
    assert ref['last_day']==11 and ref['sha256']==digest(ROOT/'early.npy')
    files=[ROOT/'early.npy',WARM/'dev.npy']
    if hidden:
        h=json.loads((V14/'early_official_test.json').read_text())
        assert h['sha256']==digest(V14/'early_official_test.npy') and h['checkpoint_sha256']==ref['checkpoint_sha256']
        files.append(V14/'early_official_test.npy')
    z=np.concatenate([np.load(f) for f in files])
    assert len(z)==len(c) and ctx[:,2].max()<STRIDE
    print('Inputs ready',len(ctx),len(z),flush=True)
    for d in (range(15,23) if hidden else range(12,16)):
        # Keep origins from the preceding date for cross-midnight transitions.
        x,j,a,rows,ptr=blocks(*frame,matches,z,max(12,d-1),d)
        idx=np.repeat(rows,np.diff(ptr))
        use=(ctx[idx,2]//86400==d)&(x[:,1]>np.log(2.5))
        idx=idx[use]
        src=prev[idx]
        t=ctx[idx,2]
        key=c[a[use]].astype(np.int64)*STRIDE+t
        assert np.all(ctx[src,2]<t) and np.all(ctx[src,1]==ctx[idx,1])
        values=x[use]
        assert np.isfinite(values).all() and abs(values).max()<65504
        for name,b in [('key',key),('source',src),('event',values.astype('f2'))]:
            dest=STORE/f'{name}_{d}.npy'
            if dest.exists():
                np.testing.assert_array_equal(b,np.load(dest,mmap_mode='r'))
                print('Prefix verified',d,name,flush=True)
            else:
                np.save(dest,b)
                dest.with_suffix('.json').write_text(json.dumps(dict(sha=digest(dest),code=digest(Path(__file__)),data=digest(Path('scripts/posterior_v13.py')))))
        print('Events',d,len(key),len(np.unique(src)),flush=True)
        del x,j,a,rows,idx,src,values
if __name__=='__main__':build('--hidden' in sys.argv)
