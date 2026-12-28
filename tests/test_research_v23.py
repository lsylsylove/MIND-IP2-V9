import unittest
import numpy as np
import torch
from scripts.set_rank_v23 import STRIDE,SetNet,bounds
from scripts.blend_joint_v22 import variants
from scripts.unify_v22 import Joint

class ResponseTests(unittest.TestCase):
    def test_only_matching_earlier_article_in_window(self):
        t=100000
        history=torch.tensor([STRIDE+t-1,2*STRIDE+t-21601,2*STRIDE+t-21600,
                              2*STRIDE+t-4,2*STRIDE+t,2*STRIDE+t,3*STRIDE+t-1])
        lo,hi=bounds(history,torch.tensor([2*STRIDE+t,4*STRIDE+t]),4)
        self.assertEqual((lo.tolist(),hi.tolist()),([2,7],[4,7]))

    def test_remove_partial_tie(self):
        history=torch.tensor([100000,100000,100000,100001,100002])
        lo,hi=bounds(history,torch.tensor([100003]),3)
        self.assertEqual((lo.item(),hi.item()),(3,5))

    def test_set_invariance(self):
        torch.manual_seed(23)
        net=SetNet().eval()
        x=torch.randn(2,4,52)
        b=torch.randn(2,4,4)
        q=torch.randn(2,8)
        valid=torch.tensor([[True,True,False,True],[False]*4])
        a,z=net(x,b,q,valid)
        self.assertEqual(float((a-z)[1].detach()),0.)
        j=[1,0,3,2]
        x[:,2]=100
        c,_=net(x[:,j],b[:,j],q,valid[:,j])
        torch.testing.assert_close(a,c)

    def test_joint_removes_intercept(self):
        net=Joint().eval()
        a=torch.randn(12,96)
        a[:,20:83]=0
        r,_=net(a)
        self.assertTrue((r==0).all())

    def test_replace_wide_only(self):
        w=np.array([3,40,41])
        x=np.ones((84,5),'f')
        old=np.full(84,.15,'f')
        d=list(variants(x,old,w))[11]
        np.testing.assert_allclose(d,np.repeat([0.,0.,.2],w),atol=1.e-7)

if __name__=='__main__':unittest.main()
