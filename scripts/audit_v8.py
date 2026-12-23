"""Paired V7 comparisons for a neural or analytic return correction."""
from pathlib import Path
import json,sys,argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.build_v8 import OUT,ROOT,load
from scripts.residual_tree import row_auc
from scripts.score_v6 import dev_scores,full_metrics
from scripts.compare_transfer import change


def report(mode,run):
    temporal=mode=='day14'
    split='train' if temporal else 'test'
    p,ctx,y,c=[load(split,k) for k in ['ptr','ctx','labels','cand']]
    w=np.diff(p)
    rows=(w>2)&(ctx[:,2]//86400>=14)
    pos=np.repeat(rows,w)
    if temporal:
        ptr=np.r_[0,w[rows].cumsum()]
        start=np.load(ROOT/'early.npy')[pos]
        base=start+np.load(ROOT.parent/'v7_return_calibration/learned/train_delta.npy')
        labels=y[pos]
        use=ctx[rows]
        ids=c[pos]
    else:
        ptr=p
        base=np.load(ROOT.parent/'v7_selected/recheck/scores.npy')
        labels=y
        use=ctx
        ids=c
        start=.6*dev_scores()+.4*np.load(ROOT.parent/'fusion_revisit_v6/dev.npy')
        start[~pos]=base[~pos]
    old=row_auc(ptr,labels,base)
    np.testing.assert_allclose(old.mean(),.770120823530024 if temporal else .8004960977820565,rtol=0,atol=1e-10)
    cutoff=12 if temporal else 14
    prev=load('train','ctx')[:,2]//86400<=cutoff
    seen=np.bincount(load('train','cand')[np.repeat(prev,np.diff(load('train','ptr')))],minlength=int(ids.max())+1)>0
    cold=2*np.add.reduceat(seen[ids],ptr[:-1],dtype=np.int32)<np.diff(ptr)
    print('V7',old.mean(),'cold',old[cold].mean(),cold.sum(),flush=True)
    result=[]
    def check(name,score):
        new=row_auc(ptr,labels,score)
        d=new-old
        row=dict(name=name,auc=new.mean(),**change(use[:,1],d),cold=d[cold].mean(),
                 late=d[use[:,2]%86400>=17*3600].mean(),empty=d[use[:,3]==0].mean(),wide=d[np.diff(ptr)>40].mean())
        print(name,*[round(row[k],7) for k in ('auc','delta','cold','late','empty','wide')],flush=True)
        result.append(row)
    def add(delta):
        if temporal:return delta
        x=np.zeros_like(base)
        x[pos]=delta
        return x
    if run:
        path=OUT/run
        cfg=json.loads((path/'config.json').read_text())
        assert temporal==(cfg['until']<14)
        z=add(np.load(path/'delta.npy'))
        for alpha in ([.75,1.,1.2] if temporal else [.5,.7,.9,1.]):
            for frac in [.5,1.]:
                check(f'{alpha}_{frac}',base+frac*((start-base)+np.float32(alpha)*z))
        dest=path/'audit.json'
    else:
        z=np.load(OUT/'features'/f'evidence_{split}.npy',mmap_mode='r')
        for col in [0,1,3,8,9,11,16,17,19,24,25,27]:
            corr=add(z[pos,col].astype('f'))
            for alpha in [.12,-.12]:
                check(f'{col}_{alpha}',base+alpha*corr)
        dest=OUT/f'analytic_{mode}.json'
    dest.write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['day14','dev'])
    p.add_argument('--run')
    report(**vars(p.parse_args()))
