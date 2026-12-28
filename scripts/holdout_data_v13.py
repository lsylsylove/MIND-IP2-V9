"""Reserve a full day between label fitting and downstream transfer evaluation."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.fusion_v13 import V9,V13,selected_rows,load
from scripts.past_clicks_v9 import features
from scripts.evaluate_v9 import Benchmark
H=V13/'holdout'

def prepare():
    rows=selected_rows('train',12)
    path=H/'known_12.npy'
    if path.exists():raise FileExistsError(path)
    x=features('train',rows,11,np.load(V9/'basis.npy'))
    np.save(path,x)
    print('Prepared earlier reader features',x.shape,flush=True)
    b=Benchmark(True)
    np.testing.assert_array_equal(np.flatnonzero(b.rows),selected_rows('train',14))
    np.save(H/'base14.npy',b.base)
    print('Day 14 holdout',len(b.cold),int(b.cold.sum()),int((b.cold&(b.w>40)).sum()),flush=True)

if __name__=='__main__':prepare()
