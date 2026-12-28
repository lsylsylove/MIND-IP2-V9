import unittest
import numpy as np
from scripts.slate_kernel_v18 import response

class MatchedTest(unittest.TestCase):
    def setUp(self):
        t=12*86400
        # A previous list with two shared neighbors, another with one,
        # and an identical list whose return ties the target timestamp.
        self.ctx=np.array([[i,u,t+dt,0] for i,(u,dt) in enumerate(
            [(1,1),(2,1),(3,1),(1,2),(2,3),(3,4),(4,4),(5,5),(6,6)])])
        self.p=np.arange(10)*3
        self.c=np.array([2,3,4,2,3,5,2,3,4,8,3,4,2,5,4,8,9,10,2,3,4,2,3,4,2,9,10])
        self.prev=np.array([-1,-1,-1,0,1,2,-1,-1,-1])
        self.off=np.array([0,0,0,0,3,6,9,9,9,9])
        self.prob=np.array([.9,.05,.05,.2,.7,.1,.01,.01,.98])
        self.z=np.random.default_rng(4).normal(size=27)
    def extract(self):
        return response(self.ctx,self.p,self.c,self.prev,self.off,self.prob,self.z,np.array([6,7]))[0]
    def test_overlap_and_ties(self):
        a=self.extract()
        np.testing.assert_allclose(a[0,[7,15,23,31]],np.log1p([1.25,1.+.25**3,1.+.5**6,0]),atol=1e-6)
        self.z[24:]+=3
        self.c[24:]=[2,3,4]
        np.testing.assert_array_equal(a,self.extract())
        self.prob[-3:]=.3
        b=self.extract()
        np.testing.assert_array_equal(a[:3],b[:3])
        self.assertGreater(abs(a[3:]-b[3:]).sum(),0)
    def test_reader_exclusion(self):
        self.ctx[6,1]=1
        a=self.extract()
        np.testing.assert_allclose(a[0,7],np.log1p(.25),atol=1e-6)
        self.prob[:3]=.15
        np.testing.assert_array_equal(a[:3],self.extract()[:3])
    def test_matching_only_target_has_no_support(self):
        self.c[21:24]=[2,8,9]
        self.assertTrue((self.extract()[3:]==0).all())
    def test_reorder(self):
        a=self.extract()
        self.c=self.c.reshape(-1,3)[:,::-1].ravel()
        self.z=self.z.reshape(-1,3)[:,::-1].ravel()
        self.prob=self.prob.reshape(-1,3)[:,::-1].ravel()
        b=self.extract().reshape(-1,3,32)[:,::-1].reshape(-1,32)
        np.testing.assert_allclose(a,b,atol=1.e-6)
    def test_window_does_not_split_timestamp(self):
        # One two-event timestamp straddles the count cutoff.
        m=1025
        n=m*2+1
        t=12*86400
        uid=np.r_[np.arange(m),np.arange(m),m]
        tm=np.r_[np.zeros(m,dtype=int),np.arange(1,m+1),m+1]+t
        tm[m]=tm[m+1]
        ctx=np.column_stack([np.arange(n),uid,tm,np.zeros(n,dtype=int)])
        p=np.arange(n+1)*3
        c=np.tile([1,2,3],n)
        prev=np.r_[np.full(m,-1),np.arange(m),-1]
        off=np.r_[0,np.cumsum((prev>=0)*3)]
        a=response(ctx,p,c,prev,off,np.full(3*m,.3),np.zeros(len(c)),np.array([n-1]))[0]
        np.testing.assert_allclose(a[:,7],np.log1p(1023),atol=1e-6)
