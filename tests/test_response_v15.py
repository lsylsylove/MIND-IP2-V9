import unittest
import numpy as np
from scripts.response_v15 import response

class ResponseTest(unittest.TestCase):
    def setUp(self):
        day=12*86400
        # Three readers and their returns, a tied request, then a later one.
        self.ctx=np.array([[i,u,day+t,0] for i,(u,t) in enumerate(
            [(1,1),(2,1),(3,1),(1,2),(2,3),(3,4),(4,4),(5,5),(6,6)])])
        self.p=np.arange(10)*3
        self.c=np.tile([2,3,4],9)
        self.prev=np.array([-1,-1,-1,0,1,2,-1,-1,-1])
        self.off=np.array([0,0,0,0,3,6,9,9,9,9])
        self.prob=np.array([.9,.05,.05,.2,.7,.1,.01,.01,.98])
        self.z=np.random.default_rng(4).normal(size=27)
        self.x=np.random.default_rng(8).normal(size=(27,5))
    def extract(self):
        return response(self.ctx,self.p,self.c,self.prev,self.off,self.prob,self.z,self.x,np.array([6,7]))[0]
    def test_zero_until_three_completed_visits(self):
        a=self.extract()
        self.assertTrue((a[:3]==0).all())
        self.assertGreater(abs(a[3:]).sum(),0)
        self.z[24:]+=3
        self.x[24:]*=4
        np.testing.assert_array_equal(a,self.extract())
        self.prob[-3:]=.3
        b=self.extract()
        np.testing.assert_array_equal(a[:3],b[:3])
        self.assertGreater(abs(a[3:]-b[3:]).sum(),0)
    def test_alignment(self):
        self.prev[3]=1
        with self.assertRaises(ValueError):self.extract()
    def test_order_equivariance(self):
        a=self.extract()
        self.c=self.c.reshape(-1,3)[:,::-1].ravel()
        self.z=self.z.reshape(-1,3)[:,::-1].ravel()
        self.x=self.x.reshape(-1,3,5)[:,::-1].reshape(-1,5)
        self.prob=self.prob.reshape(-1,3)[:,::-1].ravel()
        b=self.extract().reshape(-1,3,48)[:,::-1].reshape(-1,48)
        np.testing.assert_allclose(a,b,atol=1.e-6)
