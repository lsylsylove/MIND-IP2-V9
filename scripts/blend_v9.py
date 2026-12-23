"""Compare direct blending and replacing part of the V6 component."""
from pathlib import Path
import numpy as np
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.select_v9 import V9,Benchmark,adjust
from scripts.fusion_v9 import SOURCE
from scripts.predict_v8 import priors

def variants(run):
    b=Benchmark(False)
    current=np.load(V9/run/'dev.npy')
    original=np.load(SOURCE/'dev.npy')
    _,mixed=priors('test')
    new=np.load(V9/'response_test.npy',mmap_mode='r')
    best=adjust(b.base,b.multi,new,[0,0,.42]+[0]*15)
    runs=[]
    for method,target in [('baseline',b.base),('replace',original),('mixed',mixed)]:
        for frac in [.1,.2,.35]:
            for scale in [0.,1.]:
                z=best.copy() if scale else b.base.copy()
                z[b.multi]+=frac*(current[b.multi]-target[b.multi])
                m=b.measure(z)
                runs.append(dict(method=method,fraction=frac,signal=scale,**m))
                print(run,method,frac,scale,*(round(m[k],7) for k in ('auc','delta','cold','late','wide')),flush=True)
    (V9/run/'options.json').write_text(json.dumps(runs,indent=2))

if __name__=='__main__':variants(sys.argv[1])
