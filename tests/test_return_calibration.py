import unittest
import numpy as np
from scripts.audit_return_calibration import construct


class PastReturnTests(unittest.TestCase):
    def setUp(self):
        self.ctx=np.array([[1,8,1],[2,8,2],[3,9,2],[4,9,3]],np.int32)
        self.ctx[:,2]+=12*86400
        self.p=np.arange(0,13,3)
        self.ids=np.tile([1,2,3],4)
        self.prev=np.array([-1,0,-1,-1])
        self.off=np.array([0,0,3,3,3])
        self.prob=np.array([.98,.01,.01])
        self.neural=np.zeros(12)

    def run_case(self):
        return construct(self.ctx,self.p,self.ids,self.prev,self.off,self.prob,self.neural)

    def test_prior_feedback_is_strictly_later(self):
        x=self.run_case()
        np.testing.assert_array_equal(x[:9],0)
        self.assertGreater(x[9,0],0)
        self.assertLess(x[10,0],0)
        self.neural[3:]=100
        np.testing.assert_array_equal(self.run_case(),x)
        self.ctx[0,2]-=86400
        np.testing.assert_array_equal(self.run_case(),0)

    def test_reject_unmatched_or_invalid_returns(self):
        self.ctx[1,1]=10
        with self.assertRaises(ValueError): self.run_case()
        self.ctx[1,1]=8
        self.prob[0]=np.nan
        with self.assertRaises(ValueError): self.run_case()
