"""Stress-test older training clicks and compare the same-seed control."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.fit_v9 import Benchmark,SELECTED,SOURCE,V9,feedback,combine,row_auc
from scripts.past_clicks_v9 import features
from scripts.compare_transfer import change

def study():
    cfg=json.loads((SELECTED/'selection.json').read_text())
    b=Benchmark(False)
    x=np.load(V9/'response_test.npy',mmap_mode='r')
    original=np.load(SOURCE/'dev.npy')
    neural=np.load(V9/'fusion/dev.npy')-original
    full=np.load(SELECTED/'recheck/scores.npy')
    def run(a,dz):
        return combine(b.base,b.multi,x,feedback(a,cfg['coefs']),dz,cfg['alpha'],cfg['beta'],cfg['amount'])
    def paired(new,old):
        delta=row_auc(b.p,b.y,new)-row_auc(b.p,b.y,old)
        return dict(**change(b.ctx[:,1],delta),cold=delta[b.cold].mean(),wide=delta[b.w>40].mean())
    a=np.load(V9/'known_test.npy',mmap_mode='r')
    np.testing.assert_array_equal(full,run(a,neural))
    control=run(a,np.load(V9/'control/dev.npy')-original)
    base=combine(b.base,b.multi,x,np.zeros_like(b.base),neural,cfg['alpha'],0.,cfg['amount'])
    result=dict(fusion_vs_control=paired(full,control),feedback_vs_none={})
    print('Fusion',result['fusion_vs_control'],flush=True)
    for last in [14,11,9]:
        if last!=14:
            a=features('test',np.arange(len(b.rows)),last,np.load(V9/'basis.npy'))
        z=run(a,neural)
        result['feedback_vs_none'][last]=paired(z,base)
        print(last,result['feedback_vs_none'][last],flush=True)
    (SELECTED/'recheck/stress.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':study()
