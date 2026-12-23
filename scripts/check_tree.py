"""Compare GPU corrections with CPU LightGBM outputs on real development rows."""
import json,sys,time
from pathlib import Path
import numpy as np
import lightgbm as lgb
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.fast_tree import TreeScorer
from scripts.residual_tree import ROOT,OUT,FeatureSet,extra_features
from scripts.score_v6 import dev_scores

if __name__=='__main__':
    sel=json.loads((OUT.parent/'v6_selected/selection.json').read_text())
    runs=[ROOT/name for name in sel['trees']]
    opts=[json.loads((run/'run.json').read_text())['args'] for run in runs]
    extra={}
    for cfg in opts: extra.update(extra_features('test',cfg))
    data=FeatureSet('test',dev_scores(),extras=extra,robust=True)
    ix=np.flatnonzero(np.repeat(data.width>2,data.width))[:300000]
    x,names=data.take(ix,np.searchsorted(data.ptr,ix,side='right')-1)
    models=[lgb.Booster(model_file=str(run/'model.txt')) for run in runs]
    scorer=TreeScorer(models,names)
    for _ in range(2):
        t=time.monotonic()
        pred=scorer(x)
        print('Seconds',time.monotonic()-t)
    for run,z in zip(runs,pred):
        baseline=np.load(run/'dev_delta.npy',mmap_mode='r')[:len(ix)]
        print(run.name, 'max difference',abs(z-baseline).max(), 'unequal',np.count_nonzero(z!=baseline))
        np.testing.assert_array_equal(z,baseline)
