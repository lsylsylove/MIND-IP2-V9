"""A resumed finite-horizon cache must exactly match continuous processing."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scripts.build_exposure import build,build_depth_split


class CacheTests(unittest.TestCase):
    def test_resume_with_ties(self):
        rng=np.random.default_rng(77)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for i,split in enumerate(['train','test','official_test']):
                path=root/split
                path.mkdir()
                n=30017 if i<2 else 49
                ctx=np.zeros((n,4),np.int32)
                ctx[:,2]=rng.permutation(np.arange(n)//6)+1+i*10000
                ptr=np.r_[0,rng.integers(2,11,n).cumsum()]
                np.save(path/'ctx.npy',ctx)
                np.save(path/'ptr.npy',ptr)
                np.save(path/'cand.npy',rng.integers(1,200,ptr[-1],dtype=np.int32))
            build(root,'depth')
            for s in ('test','official_test'):
                before=np.load(root/s/'depth.npy')
                build_depth_split(root,s)
                np.testing.assert_array_equal(before,np.load(root/s/'depth.npy'))
