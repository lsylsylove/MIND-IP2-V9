"""Verify both networks on dev before applying them in chronological day blocks."""
from pathlib import Path
import json,sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.select_v10 import V10,V9,CACHE,restore,infer,load,digest,inputs

def indices(ptr,rows):
    w=np.diff(ptr)[rows]
    p=np.r_[0,w.cumsum()]
    return np.repeat(ptr[rows]-p[:-1],w)+np.arange(p[-1])

def features(day,ix,w,h,evidence):
    slate=np.load(CACHE/f'slate_{day}.npy',mmap_mode='r')
    if len(slate)!=len(ix) or len(ix)!=w.sum():raise ValueError('Unmatched slate length')
    x=np.empty((len(slate),32),np.float16)
    x[:,:20]=slate
    for start in range(0,len(ix),600000):
        sl=slice(start,start+600000)
        x[sl,20:28]=evidence[ix[sl]]
    x[:,28]=np.repeat(np.log(w),w)
    x[:,29]=np.repeat(np.log1p(h),w)
    x[:,30]=np.repeat(w<=10,w)
    x[:,31]=np.repeat(h==0,w)
    return x

def run(split):
    torch.cuda.set_per_process_memory_fraction(.1)
    torch.set_float32_matmul_precision('highest')
    dev=split=='test'
    dest=V10/f'replayed_{split}.npy'
    if dest.exists():raise FileExistsError(dest)
    ctx,p=load(split,'ctx'),load(split,'ptr')
    w=np.diff(p)
    names=['conditional','gated']
    locked={f'{name}/{k}':digest(V10/name/k) for name in names for k in ('config.json','best.pth','dev.npy')}
    code={str(path):digest(path) for path in [Path(__file__).resolve().relative_to(Path.cwd()),Path('scripts/build_v10.py'),
                Path('src/slate_feedback.cpp'),Path('scripts/train_v10.py'),Path('scripts/gated_v10.py'),Path('scripts/select_v10.py')]}
    if not dev:
        check=json.loads((V10/'replayed_test.json').read_text())
        if check['weights']!=locked or check['code']!=code:raise ValueError('Changed model')
    models=[restore(s) for s in names]
    evidence=np.ascontiguousarray(np.load(V9.parent/'v8/features'/f'evidence_{split}.npy',mmap_mode='r')[:,:8])
    output=np.zeros((3,len(evidence)),np.float32)
    total=0
    for day in np.unique(ctx[:,2]//86400):
        rows=np.flatnonzero((ctx[:,2]//86400==day)&(w>2))
        ix=indices(p,rows)
        x=features(day,ix,w[rows],ctx[rows,3],evidence)
        v=inputs(day,w[rows],ctx[rows,3])
        for j,a in enumerate([x,v]):
            d=infer(models[j],a)
            if dev:np.testing.assert_array_equal(d,np.load(V10/names[j]/'dev.npy'))
            output[j,ix]=d
        output[2,ix]=x[:,0]
        total+=len(ix)
        print('Verified day',day,len(rows),len(ix),total,flush=True)
        del x,v,d
    mask=np.repeat(w>2,w)
    assert total==mask.sum() and np.isfinite(output).all() and not output[:,~mask].any()
    np.save(dest,output)
    info=dict(weights=locked,code=code,sha256=digest(dest),n=total,split=split)
    dest.with_suffix('.json').write_text(json.dumps(info,indent=2))
    print(split,'replayed',total,info['sha256'],flush=True)

if __name__=='__main__':run(sys.argv[1])
