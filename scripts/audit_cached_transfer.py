"""Check temporal transfer of cached logits against a frozen earlier predictor."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.residual_tree import load, row_auc, ROOT, OUT
from scripts.compare_transfer import change
from scripts.pair_route import margins
from scripts.cache_ranker import digest


def audit(paths,out):
    t=load('train','ctx')
    ptr=load('train','ptr')
    ids=load('train','cand')
    w=np.diff(ptr)
    mask=t[:,2]//86400<=11
    rows=np.flatnonzero(~mask)
    seen=np.bincount(ids[np.repeat(mask,w)],minlength=int(ids.max())+1)>0
    off=np.r_[0,w[rows].cumsum()]
    ix=np.repeat(ptr[rows]-off[:-1],w[rows])+np.arange(off[-1])
    cold=2*np.add.reduceat(seen[ids[ix]],off[:-1],dtype=np.int32)<w[rows]
    y=load('train','labels')[ix]
    day=t[rows,2]//86400
    with np.load(OUT.parent/'pair_interest/data.npz') as data:
        ctx=data['ctx']
        valid=(ctx[:,2]//86400>=12)&(ctx[:,2]//86400<=14)
        pair=margins(ctx[:,2],data['c'],data['x'],data['names'].tolist())[valid]
        if not np.array_equal(ctx[valid],t[rows[w[rows]==2]]):
            raise ValueError('Pair alignment failed')
        forced=np.where(pair!=0,(pair*(2*data['y'][valid]-1)>0).astype(float),np.nan)
    result={}
    for index,path in enumerate(paths):
        cfg=json.loads(path.with_suffix('.json').read_text())
        if (cfg['split']!='train' or cfg['last_day']!=11 or cfg['ip2'] or digest(path)!=cfg['sha256']):
            raise ValueError('Unexpected prediction source')
        prediction=np.load(path,mmap_mode='r')[ix]
        values=row_auc(off,y,prediction)
        sub=w[rows]==2
        values[sub]=np.where(np.isnan(forced),values[sub],forced)
        if index==0:
            base=values
        stats={}
        for key,keep in [('day12',day==12),('day13',day==13),('day14',day==14),('late_cold',(day>=13)&cold),
                         ('late_empty',(day>=13)&(t[rows,3]==0)),('late_long',(day>=13)&(t[rows,3]>=5))]:
            stats[key]=dict(base=base[keep].mean(),auc=values[keep].mean(),**change(t[rows[keep],1],values[keep]-base[keep]))
            print(path.name,key,stats[key],flush=True)
        result[path.name]=stats
    out.write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('paths',type=Path,nargs='+')
    p.add_argument('--out',type=Path,required=True)
    audit(**vars(p.parse_args()))
