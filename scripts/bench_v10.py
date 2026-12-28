"""Compare changes against the fixed V9 scoring function."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.build_v10 import V10,CACHE,V9,load,digest
from scripts.evaluate_v9 import Benchmark
from scripts.fit_v9 import combine,feedback,row_auc
from scripts.compare_transfer import change
from scripts.residual_tree import sample

class Score(Benchmark):
    def __init__(self,temporal):
        super().__init__(temporal)
        self.day=14 if temporal else 15
        cfg=json.loads((V9/'selection.json').read_text())
        if temporal:
            root=V9.parent/'v9'
            profile=np.load(root/'response_train.npy',mmap_mode='r')[self.valid]
            known=np.load(root/'known_train.npy',mmap_mode='r')
            self.base=combine(self.base,self.multi,profile,feedback(known,cfg['coefs']),None,cfg['alpha'],cfg['beta'],0.)
        else:
            self.base=np.load(V9/'recheck/scores.npy')
        self.old=row_auc(self.p,self.y,self.base)
        target=.7743475 if temporal else cfg['auc']
        np.testing.assert_allclose(self.old.mean(),target,rtol=0,atol=1.e-7)
        print('V9',self.day,self.old.mean(),flush=True)

    def apply(self,delta,metrics=False):
        z=self.base.copy()
        z[self.multi]+=delta
        return self.measure(z,metrics)

def diagnose():
    ids=[0,1,2,3,5,6,7,8,9,10,12,13,14,16,17,18]
    for temporary in [True,False]:
        b=Score(temporary)
        x=np.load(CACHE/f'slate_{b.day}.npy',mmap_mode='r')
        assert x.shape==(b.multi.sum(),20)
        if temporary:scales=(.04/np.maximum(x[::23].astype('f').std(0),.0001)).tolist()
        results=[]
        for j in ids:
            col=x[:,j].astype('f')
            for scale in [scales[j],-scales[j]]:
                info=b.apply(np.clip(scale*col,-.4,.4))
                results.append(dict(j=j,scale=scale,**info))
                print(b.day,j,round(scale,4),*(round(info[k],7) for k in ['delta','late','cold','wide']),flush=True)
        (V10/f'diagnostic_{b.day}.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':diagnose()
