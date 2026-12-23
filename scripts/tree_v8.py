"""Use the same chronological target and negative draws as V7 to test the new evidence."""
import sys,json,argparse
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.build_v8 import ROOT,OUT,load
from scripts.fit_calibration_v7 import fit
from scripts.score_v6 import dev_scores
from scripts.score_calibration_v7 import block,trees,TreeScorer
from scripts.residual_tree import FeatureSet,extra_features
from scripts.audit_v8 import report

def data(split):
    neural=np.load(ROOT/'early.npy',mmap_mode='r') if split=='train' else dev_scores()
    extras=extra_features(split,dict(revisit=True,omission=True))
    for k in ('calibrated','evidence'):
        extras[k]=np.load(OUT/'features'/f'{k}_{split}.npy',mmap_mode='r')
    return FeatureSet(split,neural,extras=extras,robust=True)

def predict(test,model,temporal):
    w,ptr=test.width,test.ptr
    ix=np.flatnonzero(np.repeat(w>2,w))[:10000]
    x,names=test.take(ix,np.searchsorted(ptr,ix,side='right')-1)
    scorer=TreeScorer([model],names)
    results=[]
    for lo in range(0,len(w),15000):
        hi=min(lo+15000,len(w))
        keep=w[lo:hi]>2
        if temporal:
            valid=test.ctx[lo:hi,2]//86400==14
            if not (valid&keep).any():continue
        matrix=block(test,lo,hi)
        if not lo:np.testing.assert_array_equal(matrix[:,:len(ix)].cpu().numpy().T,x)
        z=trees(scorer,matrix)[0]
        if not lo:
            np.testing.assert_array_equal(z[:len(ix)],model.predict(x,num_threads=4,raw_score=True).astype('f'))
        if temporal:z=z[np.repeat(valid[keep],w[lo:hi][keep])]
        results.append(z)
    return np.concatenate(results)

def run(until):
    path=OUT/f'trees{until}'
    path.mkdir(exist_ok=False)
    temporal=until==12
    rounds=75 if temporal else 130
    (path/'config.json').write_text(json.dumps(dict(until=until,trees=rounds)))
    train=data('train')
    model=fit(train,path,until,rounds)
    result=predict(train if temporal else data('test'),model,temporal)
    np.save(path/'delta.npy',result)
    report('day14' if temporal else 'dev',path.name)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--until',type=int,choices=[12,14],default=12)
    run(p.parse_args().until)
