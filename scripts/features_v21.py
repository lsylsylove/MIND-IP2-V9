"""Recreate the day-13 features from only the prefix ending on that date."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.day13_v21 import CACHE,selection,load,ROOT,digest
from scripts.session_v14 import DATA,OUT,previous,session
from scripts.response_v15 import response as curve
from scripts.paired_response_v16 import response as pair
from scripts.slate_kernel_v18 import response as kernel
from scripts.resize_v19 import response as resize
from scripts.hazard_v20 import response as hazard

def prefix():
    ctx,p,c=[load('train',k) for k in ('ctx','ptr','cand')]
    prev=np.load(DATA/'transitions/previous.npy',mmap_mode='r')[:len(ctx)]
    off=np.load(DATA/'transitions/offsets.npy',mmap_mode='r')[:len(ctx)+1]
    w=np.diff(p)
    keep=ctx[:,2]//86400<=13
    mapping=np.full(len(ctx),-1,np.int32)
    mapping[keep]=np.arange(keep.sum())
    u=np.array(prev[keep],copy=True)
    valid=u>=0
    u[valid]=mapping[u[valid]]
    assert (u[valid]>=0).all()
    lens=np.diff(off)[keep]
    op=np.r_[0,lens.cumsum()]
    prob=np.load(ROOT/'structural/pred.npy',mmap_mode='r')[:off[-1]][np.repeat(keep,np.diff(off))]
    pos=np.repeat(keep,w)
    z=np.load(ROOT/'early.npy',mmap_mode='r')[pos]
    rows,q,selected=selection(13)
    np.testing.assert_array_equal(c[selected],c[pos][np.repeat((ctx[keep,2]//86400==13)&(w[keep]>2),w[keep])])
    return (ctx[keep],np.r_[0,w[keep].cumsum()],c[pos],u,op,prob,z),mapping[rows],pos,q

def build(groups):
    arrays,rows,sel,q=prefix()
    ctx,p,c,prev,off,prob,z=arrays
    for group in groups:
        path=CACHE/f'v{group}_13.npy'
        if path.exists():
            assert digest(path)==json.loads(path.with_suffix('.json').read_text())['sha256']
            continue
        print('Building',group,len(rows),len(c),flush=True)
        if group==14:
            v=np.load(ROOT.parent/'v9/basis.npy')
            meta=np.load(OUT/'meta.npy')[:,:2]
            raw=session(ctx,p,c,previous(ctx),prev,off,prob,z,v,meta,rows)
            ptr=q
        elif group==15:
            x=np.empty((len(c),5),'f')
            x[:,:4]=load('train','affinity')[sel,:4]
            x[:,4]=load('train','exposure')[sel,14]
            raw,ptr=curve(*arrays,x,rows)
            del x
        elif group==16:raw,ptr=pair(*arrays,rows)
        elif group==18:raw,ptr=kernel(*arrays,rows)
        elif group==19:raw,ptr=resize(ctx,p,c,rows)
        elif group==20:raw,ptr=hazard(ctx,p,c,z,rows)
        else:raise ValueError(group)
        np.testing.assert_array_equal(ptr,q)
        temp=path.with_suffix('.partial.npy')
        out=np.lib.format.open_memmap(temp,mode='w+',dtype='f2',shape=raw.shape)
        for i in range(0,len(raw),500000):
            sl=slice(i,i+500000)
            assert np.max(abs(raw[sl]))<65504
            out[sl]=raw[sl]
        out.flush()
        del raw,out
        temp.replace(path)
        path.with_suffix('.json').write_text(json.dumps(dict(prefix=13,source=digest(Path(__file__)),sha256=digest(path)),indent=2))
        print('Ready',group,flush=True)
if __name__=='__main__':build([int(i) for i in sys.argv[1:]])
