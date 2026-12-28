"""Compare each new story to earlier clicked and high-scoring unclicked alternatives."""
import sys, json, ctypes, tempfile, subprocess
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.style_v27 import load, query, digest, tensor, OUT, ROOT, DISK, cutoff_rows
from scripts.interest_v25 import lookup

V28=OUT.parent/'v28'
STORE=DISK.parent/'cache_v28'
CPP=Path('src/offers_v28.cpp')
HISTORY=12

def compress(p,ids,y,z,rows):
    if (p[0]!=0 or (np.diff(p)<1).any() or len(ids)!=len(y) or len(z)!=len(ids) or p[-1]!=len(ids)
        or not len(rows) or rows.min()<0 or rows.max()>=len(p)-1 or not np.isfinite(z).all()):
        raise ValueError('Incompatible prior list arrays')
    chosen=np.zeros((len(rows),7),'i')
    mass=np.zeros((len(rows),7),'f')
    arr=[np.ascontiguousarray(a,dtype=d) for a,d in zip([p,ids,y,z,rows],['i8','i','i1','f','i'])]+[chosen,mass]
    with tempfile.TemporaryDirectory() as tmp:
        so=Path(tmp)/'offers.so'
        subprocess.run(['g++','-O3','-fopenmp','-std=c++17','-shared','-fPIC',str(CPP),'-o',str(so)],check=True)
        fn=ctypes.CDLL(str(so)).offers
        fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*len(arr)
        fn.restype=None
        fn(len(rows),*(x.ctypes.data for x in arr))
    if not (chosen[:,0].all() and chosen[:,3].all() and np.isfinite(mass).all() and (mass.sum(1)<1.00001).all()):
        raise ValueError('Invalid previous choice set')
    return chosen,mass

def offers(cut):
    ctx,p,c,y=[load('train',k) for k in ['ctx','ptr','cand','labels']]
    rows=cutoff_rows(ctx,p,cut)
    rows=rows[np.lexsort((ctx[rows,2],ctx[rows,1]))]
    z=np.load(ROOT/'early.npy',mmap_mode='r')
    cfg=json.loads((ROOT/'early.json').read_text())
    assert cfg['last_day']==11 and not cfg['ip2'] and digest(ROOT/'early.npy')==cfg['sha256']
    chosen,mass=compress(p,c,y,z,rows)
    return ctx[rows,1],chosen,mass

def gather(users,u,x,prob):
    lo=np.searchsorted(u,users)
    hi=np.searchsorted(u,users,side='right')
    ix=hi[:,None]-np.arange(HISTORY,0,-1)
    ok=(ix>=lo[:,None])[:,:,None]
    return np.where(ok,x[ix.clip(min=0)],0),np.where(ok,prob[ix.clip(min=0)],0.)

def summaries(sim,ids,prob,target):
    # Filter duplicate stories from both channels before normalizing each page.
    valid=(ids!=0)&(ids!=target[:,None,None])
    score=sim.float().clamp(0,1)*valid
    p=prob*valid
    click=score[:,:,:3]
    skip=score[:,:,3:]
    na=valid[:,:,:3].sum(2).clamp_min(1)
    nb=valid[:,:,3:].sum(2).clamp_min(1)
    n=(valid.any(2).sum(1)+3).sqrt()
    pos=click.sum(2)/na
    surprise=(click*(1-p[:,:,:3])).sum(2)/na
    neg=skip.sum(2)/nb
    hard=(skip*p[:,:,3:]).sum(2)
    sharp=(skip.square()*p[:,:,3:]).sum(2)
    large=(click.amax(2)-skip.amax(2))
    return torch.stack([pos.sum(1)/n,click.amax((1,2)),surprise.sum(1)/n,(pos-surprise).sum(1)/n,
                        neg.sum(1)/n,skip.amax((1,2)),hard.sum(1)/n,sharp.sum(1)/n,
                        (skip*p[:,:,3:].sqrt()).amax((1,2)),(hard*(pos<=neg)).sum(1)/n,
                        (pos-neg).amax(1),(-large).amax(1)],1)

@torch.inference_mode()
def build(day,history):
    split,rows,w,pos=query(day)
    cut=12 if day<=14 else 14
    assert day>cut
    past,prob=gather(load(split,'ctx')[rows,1],*history)
    past=tensor(past)
    prob=tensor(prob)
    raw=load(split,'cand')[pos]
    keys,inverse=np.unique(raw,return_inverse=True)
    meta=tensor(np.load(OUT/'meta.npy'))
    cand=tensor(inverse.astype('i'))
    ids=tensor(raw)
    owner=tensor(np.repeat(np.arange(len(w),dtype='i'),w))
    x=torch.empty((len(pos),96),device='cuda',dtype=torch.float16)
    print('Building',day,len(rows),len(pos),len(keys),flush=True)
    for k,(name,table) in enumerate(lookup(keys,len(meta),meta)):
        for i in range(0,len(pos),65536):
            sl=slice(i,i+65536)
            r=owner[sl]
            h=past[r]
            val=table[cand[sl,None,None],h]
            x[sl,k*12:k*12+12]=summaries(val,h,prob[r],ids[sl])
        print(day,name,flush=True)
        del table
    assert torch.isfinite(x).all()
    dest=STORE/f'offers_{day}.npy'
    np.save(dest,x.cpu().numpy())
    dest.with_suffix('.json').write_text(json.dumps({'sha':digest(dest),'code':digest(Path(__file__)),
          'cpp':digest(CPP),'lookup':digest(Path('scripts/interest_v25.py')),'cut':cut},indent=2))
    print('Saved',day,torch.cuda.max_memory_allocated()/1e9,flush=True)

def inputs(day):
    dest=STORE/f'offers_{day}.npy'
    meta=json.loads(dest.with_suffix('.json').read_text())
    assert meta['sha']==digest(dest) and meta['cut']==(12 if day<=14 else 14)
    assert meta['code']==digest(Path(__file__)) and meta['cpp']==digest(CPP) and meta['lookup']==digest(Path('scripts/interest_v25.py'))
    return np.load(dest,mmap_mode='r')

if __name__=='__main__':
    STORE.mkdir(parents=True,exist_ok=True)
    current=None
    for d in map(int,sys.argv[1:]):
        cut=12 if d<=14 else 14
        if current!=cut:
            history=offers(cut)
            current=cut
        build(d,history)
