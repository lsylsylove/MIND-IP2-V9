"""Hold out later two-candidate impressions and evaluate personalized adjustments."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.build_v8 import ROOT,OUT,load
from scripts.pair_revisit import signals,combine,margins
from scripts.cache_mind import OUT as CACHE
from scripts.compare_transfer import change


def study():
    with np.load(CACHE.parent/'pair_interest/data.npz') as a:
        ctx,c,x,y,names,pos=a['ctx'],a['c'],a['x'],a['y'],a['names'].tolist(),a['pos']
    t,cand,e=signals(CACHE,['train','test'])
    assert np.array_equal(c,cand) and np.array_equal(t,ctx[:,2])
    day=t//86400
    raw=margins(t,cand,x,names)
    base=combine(raw,*e[1],10.)
    with np.load(ROOT/'pair_test.npz') as a:
        np.testing.assert_array_equal(pos[day==15],a['pos'])
        np.testing.assert_array_equal(np.sign(base[day==15]),np.sign(a['score']))
        # Saved CPU affinity margins avoid CPU/GPU floating-point drift near zero.
        base[day==15]=a['score']
    def get(group,key):
        values=[]
        for split,ix in [('train',day<15),('test',day==15)]:
            f=np.load(OUT/'features'/f'{group}_{split}.npy',mmap_mode='r') if group in ['calibrated','evidence'] else load(split,group)
            v=f[pos[ix],key].astype('d')
            values.append(v[:,0]-v[:,1])
        return np.r_[tuple(values)]
    adjust={'shown':-get('exposure',14),'gap':get('exposure',15),'cal':get('calibrated',5),
            'short':get('calibrated',9),'evidence':get('evidence',24),
            'omission':get('omission',1),'affinity':get('affinity',5)}
    def auc(score):return (score*(2*y-1)>0)+.5*(score==0)
    ref=auc(base)
    print('Pairs',[(d,(day==d).sum(),ref[day==d].mean()) for d in range(12,16)],flush=True)
    results=[]
    for name,delta in adjust.items():
        for scale in [.025,.10,.25,.5,1.,2.,-.1]:
            new=auc(base+scale*delta)
            diff=new-ref
            dates=[diff[day==d].mean() for d in [12,13,14,15]]
            row=dict(name=name,scale=scale,days=dates,transfer=diff[(day>=12)&(day<=14)].mean())
            results.append(row)
    for key in adjust:
        print(max((r for r in results if r['name']==key),key=lambda r:r['transfer']),flush=True)
    (OUT/'pair_diagnostics.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':study()
