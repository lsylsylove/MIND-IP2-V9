import numpy as np
import unittest
from scripts.hazard_v20 import response,follow

class TestObservedFollowup(unittest.TestCase):
    def setUp(self):
        t=12*86400
        self.ctx=np.array([[i,u,t+dt,5] for i,(u,dt) in enumerate(
            [(1,0),(2,0),(1,90),(3,90),(4,91),(5,301),(2,500),(6,1201),(7,3601)])])
        self.p=np.arange(len(self.ctx)+1)*3
        self.c=np.tile([4,5,6],len(self.ctx))
        self.c[:6]=[1,2,3,1,8,9]
        self.c[9:18]=np.tile([1,2,8],3)
        self.z=np.tile([1.,0.,-1.],len(self.ctx))
    def test_strict_window(self):
        out,_=response(self.ctx,self.p,self.c,self.z,np.array([3,4,5]))
        self.assertTrue((out[:3]==0).all())
        self.assertGreater(out[4,5],0)
        self.assertLess(out[5,5],0)
        self.assertTrue((out[3:6,8:]==0).all())
        self.assertGreater(out[7,13],0)
        self.assertLess(out[8,13],0)
        self.assertTrue((out[6:,16:]==0).all())
    def test_prefix(self):
        a,_=response(self.ctx,self.p,self.c,self.z,np.array([3,4,5]))
        b,_=response(self.ctx[:6],self.p[:7],self.c[:18],self.z[:18],np.array([3,4,5]))
        np.testing.assert_array_equal(a,b)
        self.ctx[6:,1]=1
        self.z[18:]=-30
        c,_=response(self.ctx,self.p,self.c,self.z,np.array([3,4,5]))
        np.testing.assert_array_equal(a,c)
    def test_tied_source(self):
        self.ctx[1,1]=1
        _,risk=follow(self.ctx,self.p)
        self.assertTrue((risk[:2]==-1).all())
        a,_=response(self.ctx,self.p,self.c,self.z,np.array([4]))
        self.assertTrue((a==0).all())
    def test_cutoff(self):
        self.ctx[:2,2]-=60
        a,_=response(self.ctx,self.p,self.c,self.z,np.array([4]))
        self.assertTrue((a==0).all())
