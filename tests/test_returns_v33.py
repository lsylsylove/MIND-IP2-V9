import unittest
import numpy as np
from scripts.trace_v33 import previous,returned
from scripts.returns_v33 import link
from scripts.aggregate_v33 import emit

class TraceTests(unittest.TestCase):
    def test_second_return_and_day_boundary(self):
        ctx=np.zeros((6,4),'i')
        ctx[:,1]=[1,1,1,1,2,2]
        ctx[:,2]=12*86400+np.array([6000,60,30,7000,600,600+21601])
        p=np.arange(7)*3
        _,q,dst,src,_=link(ctx,p,0)
        np.testing.assert_array_equal(dst,[0])
        np.testing.assert_array_equal(src,[1])
        np.testing.assert_array_equal(np.diff(q),[3,0,0,0,0,0])
        _,_,dst,src,mid=link(ctx,p,1)
        np.testing.assert_array_equal(dst,[0])
        np.testing.assert_array_equal(src,[2])
        np.testing.assert_array_equal(mid,[1])

    def test_ambiguous_visit(self):
        ctx=np.zeros((6,4),'i')
        ctx[:,1]=[1,2,1,1,1,1]
        ctx[:,2]=[3,4,1,3,5,6]
        np.testing.assert_array_equal(previous(ctx),[-1,-1,-1,-1,-1,4])

    def test_repeated_ids_outside_current_reader(self):
        p=np.array([0,3,6,8,10])
        c=np.array([3,2,1,6,5,4,1,6,2,3])
        ix,kept=returned(p,c,np.array([1,0]),np.array([3,2]))
        np.testing.assert_array_equal(ix,[3,4,5,0,1,2])
        np.testing.assert_array_equal(kept,[False,False,False,False,False,True])

    def test_no_self_query_ties_or_future(self):
        ctx=np.zeros((6,4),'i')
        ctx[:,1]=[3,1,2,4,4,2]
        ctx[:,2]=[10,11,11,11,20,21]
        p=np.arange(7)
        ids=np.array([8,8,8,8,9,8])
        t=np.array([20,10,12,10])
        u=np.array([3,1,5,2])
        a=np.array([8,8,8,8])
        val=np.array([[.1,.7,0.,0.,0.,0.,0.,0.],[.2,.4,0.,0.,0.,0.,0.,0.],
                      [.6,.1,0.,0.,0.,0.,0.,0.],[.4,.3,0.,0.,0.,0.,0.,0.]],dtype='f')
        out=np.zeros((6,32),'f')
        emit(t,u,a,val,ctx,p,ids,out,1)
        self.assertFalse(out[:,:16].any())
        self.assertFalse(out[0].any() or out[4].any())
        self.assertLess(out[1,19],0)
        self.assertGreater(out[2,19],0)
        self.assertAlmostEqual(np.expm1(out[3,16]),2*np.exp(-1/10800),places=5)
        self.assertAlmostEqual(np.expm1(out[5,16]),sum(np.exp((t[[0,1,2]]-21)/10800)),places=5)
        again=np.zeros_like(out)
        emit(t[::-1],u[::-1],a[::-1],val[::-1],ctx,p,ids,again,1)
        np.testing.assert_allclose(out,again,atol=1e-7)

if __name__=='__main__':unittest.main()
