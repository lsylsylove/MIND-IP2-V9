"""Full impressions resident on one device. Bucketing limits candidate padding."""
from pathlib import Path
import numpy as np
import torch


OPTIONAL_FEATURES = ('audience','depth','coexposure','affinity','neighbors','containment','readership','overlap','visibility','revisit','omission')


def feature_flags(cfg):
    # V1 and V2 configurations predate some feature families.
    return {name: bool(getattr(cfg,name,False)) for name in OPTIONAL_FEATURES}


class Slates:
    def __init__(self, cache, split, device='cuda', exposure=True, audience=False, depth=False, coexposure=False,
                 affinity=False, neighbors=False, containment=False, readership=False, overlap=False, visibility=False, read_labels=True, row_range=None, row_indices=None, revisit=False, omission=False):
        root = Path(cache)/split
        self.device = device
        if row_indices is not None:
            if row_range is not None:
                raise ValueError('Choose one row selection method')
            offsets = np.load(root/'ptr.npy', mmap_mode='r')
            rows = np.asarray(row_indices)
            if (rows.ndim != 1 or not len(rows) or rows.dtype.kind not in 'iu'
                or not np.all(rows[1:] > rows[:-1]) or rows[0] < 0 or rows[-1] >= len(offsets)-1):
                raise ValueError('Expected increasing impression indices')
            widths = offsets[rows+1]-offsets[rows]
            compact = np.r_[0,widths.cumsum()]
            positions = np.repeat(offsets[rows]-compact[:-1],widths)+np.arange(compact[-1])
        if row_range is not None:
            start, stop = row_range
            offsets = np.load(root/'ptr.npy', mmap_mode='r')
            if not 0 <= start < stop < len(offsets):
                raise ValueError('Invalid impression range')
            first, end = map(int, offsets[[start, stop]])
        def get(name):
            path = root/(name+'.npy')
            if row_indices is not None:
                if name == 'ptr':
                    return torch.from_numpy(compact).to(device)
                raw = np.load(path,mmap_mode='r')
                return torch.from_numpy(raw[rows if name in ('ctx','hist') else positions]).to(device)
            if row_range is None:
                return torch.from_numpy(np.load(path)).to(device)
            raw = np.load(path, mmap_mode='c')
            if name == 'ptr':
                chunk = raw[start:stop+1] - first
            elif name in ('hist','ctx'):
                chunk = raw[start:stop]
            else:
                chunk = raw[first:end]
            return torch.from_numpy(chunk).to(device)
        self.ptr = get('ptr')
        self.ids = get('cand')
        self.hist = get('hist')
        self.ctx = get('ctx')
        self.y = get('labels') if read_labels and split != 'official_test' else None
        self.exposure = get('exposure') if exposure else None
        self.audience = get('audience') if audience else None
        self.depth = get('depth') if depth else None
        self.coexposure = get('coexposure') if coexposure else None
        self.affinity = get('affinity') if affinity else None
        self.neighbors = get('neighbors') if neighbors else None
        self.containment = get('containment') if containment else None
        self.readership = get('readership') if readership else None
        self.overlap = get('overlap') if overlap else None
        self.visibility = get('visibility') if visibility else None
        self.revisit = get('revisit') if revisit else None
        self.omission = get('omission') if omission else None
        self.n = len(self.hist)
        self.width = self.ptr.diff()
        self.buckets = []
        lower = 0
        for width in [8,16,24,32,48,64,80,96,128,160,192,256,320]:
            rows = torch.where((self.width>lower)&(self.width<=width))[0]
            if len(rows):
                self.buckets.append((width,rows))
            lower=width
        if sum(len(x) for w,x in self.buckets)!=self.n or self.ptr[-1]!=len(self.ids):
            raise ValueError('Missing impressions or invalid width')

    def batches(self, batch, shuffle=False, budget=100000):
        groups = []
        for width, rows in self.buckets:
            if shuffle:
                rows = rows[torch.randperm(len(rows),device=self.device)]
            groups.extend((width,ix) for ix in rows.split(min(batch,max(1,budget//width))))
        if shuffle:
            np.random.shuffle(groups)
        for width, ix in groups:
            yield self.batch(ix,width)

    def batch(self, ix, width):
        col = torch.arange(width,device=self.device)
        mask = col[None,:] < self.width[ix,None]
        pos = (self.ptr[ix,None]+col).masked_fill(~mask,0)
        cand = self.ids[pos].masked_fill(~mask,0)
        y = self.y[pos].bool() & mask if self.y is not None else None
        feats = self.exposure[pos].float() if self.exposure is not None else None
        extra = [getattr(self,key) for key in OPTIONAL_FEATURES]
        if any(x is not None for x in extra):
            feats = torch.cat([feats]+[x[pos].float() for x in extra if x is not None],-1)
        return ix, pos, mask, self.hist[ix], cand, y, feats, self.ctx[ix]


def rank_metrics(scores, y, mask):
    """Exact submission ranks with original candidate order breaking ties."""
    order = scores.float().masked_fill(~mask,-torch.inf).argsort(descending=True,stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(1,order,torch.arange(1,1+order.size(1),device=order.device).expand_as(order))
    n = mask.sum(1)
    p = y.sum(1)
    auc = (((n[:,None]-rank)*y).sum(1)-p*(p-1)/2)/(p*(n-p))
    mrr = (y/rank).sum(1)/p
    dcgs = []
    discount = 1/torch.log2(rank.float()+1)
    for k in (5,10):
        ideal = (1/torch.log2(torch.arange(2,k+2,device=order.device).float())).cumsum(0)
        dcgs.append((discount*y*(rank<=k)).sum(1)/ideal[p.clamp(1,k)-1])
    return torch.stack([auc,mrr,*dcgs],1)


def summarize(metrics,ctx):
    if not torch.isfinite(metrics).all():
        raise ValueError('Nonfinite metrics')
    keys=['auc','mrr','ndcg5','ndcg10']
    output = dict(zip(keys,metrics.double().mean(0).tolist()))
    output['impressions']=len(metrics)
    for key, group in [('empty',ctx[:,3]==0),('short',(ctx[:,3]>0)&(ctx[:,3]<5)),('long',ctx[:,3]>=5)]:
        if group.any():
            output[key]=metrics[group,0].double().mean().item()
    return output


def shard_batches(cache,device,features,rows_per_shard,batch,budget,skip_pairs=False):
    """Shuffle contiguous shards and then rows within width buckets in each shard."""
    n=len(np.load(Path(cache)/'train/ctx.npy',mmap_mode='r'))
    if rows_per_shard<1:
        raise ValueError('A training shard needs at least one row')
    starts=np.arange(0,n,rows_per_shard)
    np.random.shuffle(starts)
    for start in starts:
        part=Slates(cache,'train',device,row_range=(start,min(start+rows_per_shard,n)),**features)
        if skip_pairs:
            part.buckets=[(w,ix[part.width[ix]>2]) for w,ix in part.buckets]
        yield from part.batches(batch,True,budget)
        del part
