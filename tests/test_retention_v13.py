import unittest
import numpy as np
from scripts.retention_v13 import matched
from scripts.innovation_v13 import aggregate


class TestCompletedReturns(unittest.TestCase):
    def data(self):
        # Returns 3 and 5 are tied. Page 6 is the first to have seen their evidence.
        t=np.array([1,3,2,5,2,5,7,9])
        users=np.array([1,1,2,2,3,3,4,4])
        ctx=np.stack([np.arange(8),users,t+14*86400,np.ones(8,dtype=int)],1)
        p=np.arange(0,17,2)
        c=np.array([1,2,2,3,1,2,2,3,1,2,2,3,1,2,2,3])
        prev=np.array([-1,0,-1,2,-1,4,-1,6])
        off=np.r_[0,np.cumsum((prev>=0)*2)]
        seen=np.tile([0,1],4)
        return ctx,p,c,prev,off,seen

    def test_same_second_and_same_reader(self):
        ctx,p,c,prev,off,seen=self.data()
        z=matched(ctx,p,c,prev,off,seen)
        np.testing.assert_array_equal(z[2:4],z[4:6])
        self.assertAlmostEqual(z[2,1],np.log(2),places=6)
        self.assertAlmostEqual(z[6,1],np.log(4),places=6)
        ctx[6:,1]=1
        b=matched(ctx,p,c,prev,off,seen)
        self.assertAlmostEqual(b[6,1],np.log(3),places=6)
        self.assertEqual(z[2,18],1.)
        self.assertEqual(z[2,19],0.)

    def test_prefix_independent_of_later_events(self):
        ctx,p,c,prev,off,seen=self.data()
        post=np.tile([[.5,.8,.9],[.5,.2,.1]],(4,1))
        raw=np.tile([.75,.25],4)
        def read():
            return aggregate(ctx,p,c,prev,off,raw,np.zeros(len(c)),post,np.arange(len(ctx)))
        a=read()
        post[2:]=.5
        b=read()
        np.testing.assert_array_equal(a[:12],b[:12])
        self.assertTrue(np.any(a[12:]!=b[12:]))
        self.assertTrue(np.all(a[:6]==0))
        with self.assertRaises(ValueError):
            ctx[1,2]=ctx[0,2]
            read()
