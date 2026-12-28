import unittest
from unittest.mock import patch
import numpy as np
from scripts.pair_review_v29 import support
from scripts.learn_pairs_v30 import features
from scripts.consensus_v31 import consensus
from scripts.audit_pairs_v31 import check

class PairedEvidenceTests(unittest.TestCase):
    def test_tied_and_nonchronological_rows(self):
        t=np.array([50,10,20,20,30,20])
        k=np.array([2,2,2,2,5,5])
        np.testing.assert_array_equal(support(k,t),[3,0,1,1,1,0])

    def fixture(self):
        t=np.array([10,20,20,30,50])
        key=np.array([2,2,2,2,2])
        ctx=np.zeros((5,4),dtype='i')
        ctx[:,2]=t
        return dict(ctx=ctx,key=key,n=support(key,t),prior=np.array([.1,-.8,.6,.2,.3]),
                    raw=np.array([-.25,.7,.3,-.6,.4]),base=np.arange(5)*.1,
                    signed=np.array([0,0,0,1,-1]),returns=np.array([0,0,0,1,3]))

    def test_swap_is_antisymmetric(self):
        d=self.fixture()
        x=features(d)
        for key in ['prior','base','signed','raw']:d[key]*=-1
        np.testing.assert_allclose(features(d),-x,atol=1e-7)

    def test_prefix_invariance(self):
        d=self.fixture()
        x=features(d)
        cut={k:v[:3] for k,v in d.items()}
        np.testing.assert_array_equal(features(cut),x[:3])
        d['prior'][2]+=1
        np.testing.assert_array_equal(features(d)[:2],x[:2])

    def test_disagree_tie_and_threshold(self):
        d=self.fixture()
        d['n']=np.array([0,5,49,50,3])
        with patch('scripts.consensus_v31.blend',return_value=np.array([1,-1,-1,-1,0.])), \
             patch('scripts.consensus_v31.linear',return_value=np.array([2,1,-2,-2,2.])):
            z=consensus(d,{'limit':50},{'limit':50})
            np.testing.assert_array_equal(z,[1,0,-1,0,0])

    def test_archive_swap_validation(self):
        check(b'[1,2]',b'[2,1]',2,True)
        check(b'[1,2,3]',b'[1,2,3]',3,False)
        for new,n,changed in [(b'[1,1]',2,True),(b'[2,1]',2,False),(b'[1,2]',2,True),(b'[3,2,1]',3,True)]:
            with self.assertRaises(ValueError):
                check(b'[1,2]',new,n,changed)

if __name__=='__main__':unittest.main()
