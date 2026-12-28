import unittest
import numpy as np
from scripts.paired_response_v16 import response

class PairTest(unittest.TestCase):
    def setUp(self):
        t=12*86400
        self.ctx=np.array([[i,u,t+dt,0] for i,(u,dt) in enumerate(
            [(1,1),(2,1),(3,1),(1,2),(2,3),(3,4),(4,4),(5,5),(6,6)])])
        self.p=np.arange(10)*3
        self.c=np.array([2,3,4,2,3,5,2,4,5,8,3,4,2,5,4,8,9,10,2,3,4,2,3,4,2,9,10])
        self.prev=np.array([-1,-1,-1,0,1,2,-1,-1,-1])
        self.off=np.array([0,0,0,0,3,6,9,9,9,9])
        self.prob=np.array([.9,.05,.05,.2,.7,.1,.01,.01,.98])
        self.z=np.random.default_rng(4).normal(size=27)
    def extract(self):
        return response(self.ctx,self.p,self.c,self.prev,self.off,self.prob,self.z,np.array([6,7]))[0]
    def test_strict_time_and_direction(self):
        a=self.extract()
        self.assertTrue((a[:3]==0).all())
        self.assertGreater(abs(a[3]).sum(),0)
        self.assertTrue((a[4:]==0).all())
        self.z[24:]+=3
        self.c[24:]=[2,3,4]
        np.testing.assert_array_equal(a,self.extract())
        self.prob[-3:]=.3
        b=self.extract()
        np.testing.assert_array_equal(a[:3],b[:3])
        self.assertGreater(abs(a[3:]-b[3:]).sum(),0)
    def test_disjoint_neighbors(self):
        self.c[21:24]=[2,8,9]
        self.assertTrue((self.extract()==0).all())
    def test_alignment(self):
        self.prev[3]=1
        with self.assertRaises(ValueError):self.extract()
    def test_reorder(self):
        a=self.extract()
        self.c=self.c.reshape(-1,3)[:,::-1].ravel()
        self.z=self.z.reshape(-1,3)[:,::-1].ravel()
        self.prob=self.prob.reshape(-1,3)[:,::-1].ravel()
        b=self.extract().reshape(-1,3,32)[:,::-1].reshape(-1,32)
        np.testing.assert_allclose(a,b,atol=1.e-6)
    def test_eviction_across_block_and_ties(self):
        # Three completed returns at offsets 3..5. A query at 32771
        # retains offset 3. The next query has only two returns left.
        n=32774
        ctx=np.column_stack([np.arange(n),np.arange(n),np.arange(n)+12*86400,np.zeros(n,dtype=int)])
        ctx[3:6,1]=ctx[:3,1]
        p=np.arange(n+1)*3
        c=np.tile([2,3,4],n)
        c[:9]=self.c[:9]
        prev=np.full(n,-1)
        prev[3:6]=np.arange(3)
        off=np.r_[0,np.cumsum((prev>=0)*3)]
        z=np.zeros(len(c),'f')
        z[:9]=self.z[:9]
        rows=np.array([32767,32771,32772])
        a=response(ctx,p,c,prev,off,self.prob,z,rows)[0].reshape(3,3,32)
        np.testing.assert_array_equal(a[0],a[1])
        self.assertTrue(abs(a[0]).sum()>0)
        self.assertTrue((a[2]==0).all())
        ctx[32772,2]=ctx[32771,2]
        b=response(ctx,p,c,prev,off,self.prob,z,rows)[0].reshape(3,3,32)
        np.testing.assert_array_equal(b[1],b[2])
        np.testing.assert_array_equal(b[:2],a[:2])
