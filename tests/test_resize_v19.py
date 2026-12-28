import unittest
import numpy as np
from scripts.resize_v19 import response

class TestResize(unittest.TestCase):
    def setUp(self):
        t=12*86400
        self.ctx=np.array([[i,u,t+dt,0] for i,(u,dt) in enumerate(
            [(1,1),(1,2),(2,2),(3,3),(4,4)])])
        self.p=np.array([0,6,9,12,15,18])
        self.ids=np.array([1,2,3,4,5,6,1,2,7,1,3,7,1,3,7,8,9,10])
    def features(self):
        return response(self.ctx,self.p,self.ids,np.array([2,3]))[0]
    def test_time_and_direction(self):
        x=self.features()
        self.assertTrue((x[:3]==0).all())
        self.assertGreater(x[3,0],0)
        self.assertLess(x[4,0],0)
        self.assertGreater(x[3,25],0)
        self.assertLess(x[5,25],0)
        self.ids[-3:]=[1,2,3]
        np.testing.assert_array_equal(x,self.features())
    def test_ambiguous(self):
        self.ctx[2,1]=1
        self.assertTrue((self.features()==0).all())
    def test_timeout(self):
        self.ctx[1:,2]+=3601
        self.assertTrue((self.features()==0).all())
    def test_reorder(self):
        a=self.features()
        self.ids=np.concatenate([self.ids[l:r][::-1] for l,r in zip(self.p[:-1],self.p[1:])])
        np.testing.assert_array_equal(a,self.features().reshape(-1,3,32)[:,::-1].reshape(-1,32))
