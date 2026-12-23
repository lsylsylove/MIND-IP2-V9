import unittest
import numpy as np
import torch
from scripts.build_v8 import evidence
from scripts.neural_v8 import Correction


class EvidenceTest(unittest.TestCase):
    def test_same_second_is_excluded_and_future_scores_irrelevant(self):
        ctx=np.array([[1,9,3],[2,9,4],[3,4,4],[4,6,5],[5,5,7205]])
        ctx[:,2]+=12*86400
        p=np.arange(0,16,3)
        cand=np.tile([1,2,3],5)
        prev=np.array([-1,0,-1,-1,-1])
        off=np.array([0,0,3,3,3,3])
        prob=np.array([.96,.02,.02],np.float32)
        logits=np.zeros(15,np.float32)
        def compute(): return evidence(ctx,p,cand,prev,off,prob,logits)
        x=compute()
        np.testing.assert_array_equal(x[:9],0)
        self.assertGreater(x[9,0],0)
        self.assertLess(x[10,0],0)
        self.assertLess(x[12,16],x[9,16])
        self.assertEqual(x[12,0],x[9,0])
        logits[3:]=np.linspace(-10,10,12)
        np.testing.assert_array_equal(compute(),x)
        ctx[1,2]=ctx[0,2]
        with self.assertRaises(ValueError): compute()

    def test_padding_and_permutation(self):
        torch.manual_seed(6)
        net=Correction(torch.zeros(6),torch.ones(6)).eval()
        x=torch.randn(3,5,6)
        mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,0],[1,1,1,1,1]],dtype=torch.bool)
        score=torch.randn(3,5)
        h=torch.arange(3)
        out=net(x,mask,score,h)
        torch.testing.assert_close((out*mask).sum(1),torch.zeros(3),rtol=0,atol=1e-6)
        perm=torch.tensor([4,2,0,1,3])
        x[~mask]=100.
        score[~mask]=90.
        result=net(x[:,perm],mask[:,perm],score[:,perm],h)
        torch.testing.assert_close(result[mask[:,perm]],out[:,perm][mask[:,perm]])

    def test_recent_completed_visits_remain_within_reader(self):
        from scripts.reader_v8 import previous
        ctx=np.array([[1,10,3],[2,11,2],[3,10,2],[4,10,3],[5,11,4],[6,12,9]])
        recent=previous(ctx,np.array([0,1,2]),np.array([2,3,4,5]),2)
        np.testing.assert_array_equal(recent,[[-1,-1],[2,-1],[1,-1],[-1,-1]])

    def test_routing_preserves_singletons_and_original_inputs(self):
        from scripts.select_v8 import compute
        ref=np.array([9,1,-1,3,4,5],np.float32)
        mask=np.array([0,0,0,1,1,1],bool)
        start=np.array([2,3,4],np.float32)
        nn=np.array([1,0,-1],np.float32)
        trees=np.array([0,1,0],np.float32)
        signals=(np.array([[1,2]]),np.array([1.]),np.array([-.6]),np.array([-.7]))
        data=(ref,mask,start,nn,trees,signals)
        values=compute(data,dict(nn=.25,tree=.5,scale=.8,pair='both'))
        np.testing.assert_allclose(values,[9,-.3,.3,2.45,3.65,4.05],rtol=1e-6)
        np.testing.assert_array_equal(ref,[9,1,-1,3,4,5])
        second=compute(data,dict(nn=.25,tree=.5,scale=.8,pair='repeat'))
        np.testing.assert_array_equal(second[3:],values[3:])
        self.assertGreater(second[1],second[2])
