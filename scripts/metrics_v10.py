"""Impression-wise metrics for rechecking candidate scores before export."""
import ctypes,subprocess,tempfile
from functools import lru_cache
from pathlib import Path
import numpy as np

@lru_cache(None)
def library():
    with tempfile.TemporaryDirectory() as folder:
        so=Path(folder)/'metrics.so'
        subprocess.run(['g++','-std=c++17','-fopenmp','-march=native','-fPIC','-shared','-O3','src/metrics_v10.cpp','-o',str(so)],check=True)
        fn=ctypes.CDLL(str(so)).metrics
        fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*4
        fn.restype=None
        return fn

def metrics(p,y,z):
    if (len(p)<2 or p[0]!=0 or (np.diff(p)<2).any() or p[-1]!=len(z) or len(z)!=len(y) or
        z.ndim!=1 or y.ndim!=1 or not np.isfinite(z).all() or not ((y==0)|(y==1)).all()):
        raise ValueError('Invalid labeled slates')
    out=np.empty((len(p)-1,4),np.float64)
    a=[np.ascontiguousarray(p,np.int64),np.ascontiguousarray(y,np.int8),np.ascontiguousarray(z,np.float32),out]
    library()(len(out),*(v.ctypes.data for v in a))
    if not np.isfinite(out).all():raise ValueError('Invalid labels in one or more slates')
    return out
