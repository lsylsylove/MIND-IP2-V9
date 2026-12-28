"""Summarize a reader's choices relative to prior offers and a frozen choice model."""
from pathlib import Path
import json, sys
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.interest_v25 import OUT, query, load, tensor, digest, indices
from scripts.lexical_v25 import DATA
from scripts.hazard_v20 import WARM, ROOT, V14

V27 = OUT.parent / 'v27'
DISK = DATA.parents[1] / 'cache_v27'
DIM = 64

def headlines():
    n = len(np.load(OUT / 'meta.npy'))
    style = np.zeros((n, 32), 'f')
    known = np.zeros(n, bool)
    for split in ('train', 'test', 'official_test'):
        for line in (DATA / split / 'news.tsv').open():
            raw, cat, sub, title, desc, link, te, ae = line.rstrip('\r\n').split('\t')
            i = int(raw[1:])
            if known[i]:
                continue
            known[i] = True
            s = title.lower()
            words = s.split()
            first = words[0] if words else ''
            tag = [e.get('Type') for e in json.loads(te or '[]')]
            style[i] = [
                len(title)/65, len(words)/10, np.log1p(len(desc))/5, not desc, len(desc)>200,
                sum(w.istitle() for w in title.split())/10, sum(w.isupper() for w in title.split())/3,
                any(c.isdigit() for c in s), first.isdecimal(), '?' in s, ':' in s, '"' in s or "'" in s,
                '!' in s, '$' in s, ' - ' in s, ',' in s,
                first in {'why','where','who','what','how','when'}, 'you' in words or 'your' in words,
                'i' in words or 'my' in words, 'video' in sub or 'watch' in words,
                'photo' in sub or 'gallery' in sub or 'photos' in words,
                'local' in sub, 'us' in sub, 'politic' in sub, link.rsplit('/',1)[-1].startswith('BB'),
                len(tag)/3, not tag, 'P' in tag, 'G' in tag, 'O' in tag, 'L' in tag, 'J' in tag]
    assert known.sum() == n-1
    return style

def average_rows(x, lengths):
    return torch.segment_reduce(x, 'mean', lengths=lengths)

def features(ctx, w, item, early, exposure, affinity, style):
    """Compute relative features only within the current impression."""
    n = len(item)
    r = torch.repeat_interleave(torch.arange(len(w), device=w.device), w, output_size=n)
    z = early.float()
    top = torch.segment_reduce(z, 'max', lengths=w)
    c = (z - top[r]).exp()
    p = c / torch.segment_reduce(c, 'sum', lengths=w)[r]
    sc = (z-average_rows(z,w)[r]).clamp(-6,6)
    vals = torch.stack([sc, sc.abs(), sc.square()/3, (z==top[r]).float(), (z>=top[r]-.5).float(),
                        p, (p*w[r]).log1p(), (sc>0).float()],1)
    exp = exposure.float()
    aff = affinity.float()
    comp = torch.stack((aff[:,0]-aff[:,4]/3, aff[:,1]-aff[:,5]/3,
                        aff[:,2]-aff[:,6]/3, aff[:,3]-aff[:,7]/3),1)
    raw = torch.cat([vals, exp, aff[:,:4], comp, style[item]],1)
    assert raw.size(1) == DIM
    raw = raw-average_rows(raw,w)[r]
    return raw, p, r

def source(split):
    path = {'train':ROOT/'early.npy','test':WARM/'dev.npy','official_test':V14/'early_official_test.npy'}[split]
    info = json.loads((ROOT/'early.json').read_text())
    assert info['last_day']==11 and not info['ip2'] and info['checkpoint_sha256']==digest(WARM/'best.pth')
    if split=='official_test':
        sec = json.loads(path.with_suffix('.json').read_text())
        assert sec['checkpoint_sha256']==info['checkpoint_sha256'] and sec['sha256']==digest(path)
    if split=='train':
        assert info['sha256']==digest(path)
    early = np.load(path,mmap_mode='r')
    arrays = [load(split,k) for k in ['cand','exposure','affinity']]
    assert len(early)==len(arrays[0])==len(arrays[1])==len(arrays[2])
    return [arrays[0],early,*arrays[1:]]

def blocks(split,rows,style):
    arrays = source(split)
    p,ctx = load(split,'ptr'),load(split,'ctx')
    w = np.diff(p)
    for i in range(0,len(rows),25000):
        batch = rows[i:i+25000]
        ix = indices(p,batch)
        width = tensor(w[batch])
        x,prob,sel = features(ctx[batch],width,*(tensor(a[ix]) for a in arrays),style)
        yield batch,ix,width,x,prob,sel

def contrasts(w,y,x,prob,r):
    pos = torch.segment_reduce(y,'sum',lengths=w)
    if (pos<=0).any() or (pos>=w).any():
        raise ValueError('Expected both positive and negative alternatives')
    clicked = y / pos[r]
    # Each page is one draw, so heavy multi-click sessions cannot dominate.
    pick = torch.segment_reduce(x*clicked[:,None],'sum',lengths=w)
    exp = torch.segment_reduce(x*prob[:,None],'sum',lengths=w)
    return torch.cat((pick,pick-exp),1)

def cutoff_rows(ctx,p,day):
    if day not in (12,14):
        raise ValueError('Unsupported cutoff')
    return np.flatnonzero((ctx[:,2] < (day+1)*86400) & (np.diff(p)>1))

@torch.inference_mode()
def users(cut,style):
    ctx,p,y = (load('train',k) for k in ['ctx','ptr','labels'])
    rows = cutoff_rows(ctx,p,cut)
    n = int(ctx[:,1].max())+1
    agg = torch.zeros((n,2*DIM+1),device='cuda')
    for i,(batch,ix,w,x,prob,r) in enumerate(blocks('train',rows,style)):
        pair = contrasts(w,tensor(y[ix]).float(),x,prob,r)
        ids = tensor(ctx[batch,1].astype('int64'))
        agg.index_add_(0,ids,torch.cat((pair,torch.ones_like(pair[:,:1])),1))
        if i%16==0: print('History',cut,i,len(batch),flush=True)
    assert int(agg[:,-1].sum())==len(rows)
    # Shrink estimates of preference from users who have seen very few lists.
    agg[:,:-1] /= torch.sqrt(4+agg[:, -1:])
    agg[:,-1] = torch.log1p(agg[:,-1])
    assert agg.isfinite().all()
    save(f'prior{cut}',agg.cpu().numpy(),cut)

def save(name,x,cut):
    path = DISK/(name+'.npy')
    np.save(path,x)
    info = dict(sha=digest(path),shape=list(x.shape),cut=cut,code=digest(Path(__file__)))
    path.with_suffix('.json').write_text(json.dumps(info,indent=2))
    print(name,info['shape'],info['sha'][:10],flush=True)

def cached(name,cut):
    path = DISK/(name+'.npy')
    info = json.loads(path.with_suffix('.json').read_text())
    assert info['code']==digest(Path(__file__)) and info['sha']==digest(path) and info['cut']==cut
    return np.load(path,mmap_mode='r')

@torch.inference_mode()
def build(day,style):
    split,rows,w,pos = query(day)
    cut = 12 if day<=14 else 14
    assert day>cut
    start = 0
    dest = np.empty((len(pos),DIM),'f2')
    for batch,ix,width,x,prob,r in blocks(split,rows,style):
        stop = start+len(ix)
        assert np.array_equal(pos[start:stop],ix)
        dest[start:stop] = x.half().cpu().numpy()
        start=stop
    assert start==len(pos) and np.isfinite(dest[::71]).all()
    save(f'current{day}',dest,cut)

if __name__=='__main__':
    DISK.mkdir(exist_ok=True,parents=True)
    style=tensor(headlines())
    for name in sys.argv[1:]:
        if name.startswith('p'):users(int(name[1:]),style)
        else:build(int(name),style)
