"""Boundary conditions of the frozen V21 routing and training rules."""
import unittest
import numpy as np
import torch
from scripts.train_offset_v21 import group,fit,CUTOFF
from scripts.route_offset_v21 import variants

class TestOffset(unittest.TestCase):
    def test_widths(self):
        np.testing.assert_array_equal(group(np.array([3,10,11,40,41])),[0,0,1,1,2])
        self.assertEqual(CUTOFF,13*86400+16*3600)

    def test_routing(self):
        w=np.array([2,3,40,41,41])
        cold=np.array([False,False,False,False,True])
        raw=np.zeros((w.sum(),6),np.float32)
        raw[2:,3]=.2
        raw[2:,5]=-.4
        out=list(variants(raw,w,cold))
        self.assertEqual(len(out),6)
        np.testing.assert_allclose(out[3],np.repeat([0.,-.1,-.1,.05,-.1],w))
        np.testing.assert_allclose(out[0],np.repeat([0.,-.1,-.1,0.,-.1],w))

    def test_regularization(self):
        rng=np.random.default_rng(21)
        a=rng.normal(size=(8000,3))
        s=np.where(rng.random(len(a))<1/(1+np.exp(-a[:,0]+.65*a[:,1])),1.,-1.)
        x=torch.tensor(a*s[:,None],dtype=torch.float32)
        c=fit(x)
        self.assertTrue(.8<c[0].item()<1.2)
        self.assertLess(c[1].item(),-.4)
        self.assertLess(abs(c[2].item()),.1)
        torch.testing.assert_close(fit(x, c),fit(x, c.clone()))

if __name__=='__main__':unittest.main()
