"""Audit unrefreshed scores by the number of informative alternatives."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.select_response_v15 import *
ctx,p,y,c,w,cold,base=data(15)
a=np.load(V15/'parts_15.npy',mmap_mode='r')
d=combine(a,w,3)
plain=unrefreshed(w,cold)
for z in [plain,base]:
    delta=metrics(p,y,z+d)[:,0]-metrics(p,y,z)[:,0]
    for lo,hi in [(3,5),(6,10),(11,20),(21,40),(41,1000)]:
        k=(w>=lo)&(w<=hi)
        s=k&cold
        print(lo,hi,k.sum(),s.sum(),delta[k].mean(),delta[s].mean(),delta[s].sum(),flush=True)
    for cutoff in (0,5,12,17,20,22):
        t=(ctx[:,2]%86400)//3600
        s=cold&(t>=cutoff)
        if s.any():print(cutoff,s.sum(),delta[s].mean(),np.percentile(w[s],[10,50,90]))
