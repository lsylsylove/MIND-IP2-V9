"""Parallel ranking with an independent read-back of every raw impression and rank."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import tempfile

import numpy as np
from src.submission import ranks_from_scores


def _part(args):
    directory,behavior,offset,start,stop,scores_file,labeled,part=args
    ptr,ctx,ids=[np.load(directory/(key+'.npy'),mmap_mode='r') for key in ('ptr','ctx','cand')]
    scores=np.load(scores_file,mmap_mode='r')
    with behavior.open('rb') as source,part.open('w') as output:
        source.seek(offset)
        for j in range(start,stop):
            fields=source.readline().rstrip(b'\r\n').split(b'\t')
            left,right=ptr[j:j+2]
            if len(fields)!=5 or not fields[0].isdigit() or int(fields[0])!=ctx[j,0]:
                raise ValueError(f'Raw impression mismatch at row {j}')
            names=fields[4].split()
            if labeled:
                if any(x[-2:] not in (b'-0',b'-1') for x in names):
                    raise ValueError(f'Invalid dev label at row {j}')
                names=[x[:-2] for x in names]
            if len(names)!=right-left or any(x[:1]!=b'N' for x in names) or (
                    [int(x[1:]) for x in names]!=ids[left:right].tolist()):
                raise ValueError(f'Raw candidate IDs or order differ at row {j}')
            ranks=ranks_from_scores(scores[left:right])
            output.write(fields[0].decode('ascii')+' ['+','.join(map(str,ranks))+']\n')
    # Check the text independently of the cached article IDs, including the stable tie rule.
    with behavior.open('rb') as source,part.open('rb') as predictions:
        source.seek(offset)
        for j in range(start,stop):
            raw=source.readline().rstrip().split(b'\t')
            imp,encoded=predictions.readline().rstrip().split(b' ',1)
            ranks=json.loads(encoded)
            n=len(raw[4].split())
            if imp!=raw[0] or len(ranks)!=n or sorted(ranks)!=list(range(1,n+1)):
                raise ValueError(f'Invalid submission at row {j}')
            values=scores[ptr[j]:ptr[j+1]]
            indices=sorted(range(n),key=ranks.__getitem__)
            if any(values[i]<values[k] or (values[i]==values[k] and i>k)
                   for i,k in zip(indices,indices[1:])):
                raise ValueError(f'Score/rank disagreement at row {j}')
        if predictions.read(1):
            raise ValueError('Extra predictions')
    return stop-start


def write_hidden_ranks(directory,behavior,scores,destination,workers=6,*,labeled=False):
    """Keep the original row order. Spawn CPU workers without inheriting the CUDA context."""
    n=len(np.load(directory/'ctx.npy',mmap_mode='r'))
    ptr=np.load(directory/'ptr.npy',mmap_mode='r')
    if not n or len(ptr)!=n+1 or ptr[0]!=0 or ptr[-1]!=len(scores) or (ptr[1:]<=ptr[:-1]).any():
        raise ValueError('Invalid candidate offsets')
    step=(n+workers-1)//workers
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        scratch=Path(scratch)
        data=scratch/'scores.npy'
        np.save(data,scores)
        jobs=[]
        with behavior.open('rb') as f:
            for j,line in enumerate(f):
                if j%step==0:
                    jobs.append((directory,behavior,f.tell()-len(line),j,min(j+step,n),data,labeled,scratch/f'{j}.txt'))
            if not jobs or j+1!=n:
                raise ValueError('Raw impression coverage differs from cache')
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
            if sum(pool.map(_part,jobs))!=n:
                raise ValueError('Incomplete ranking')
        with destination.open('wb') as f:
            for job in jobs:
                with job[-1].open('rb') as chunk:
                    shutil.copyfileobj(chunk,f,length=2**20)
