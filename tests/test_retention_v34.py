import unittest
import numpy as np
from scripts.aggregate_v34 import normalized, likelihood
from scripts.retention_v34 import features
from scripts.transition_features import observations

class RetentionTests(unittest.TestCase):
    def test_observer_cannot_see_target_presence(self):
        def make(kept):
            ctx=np.array([[0,1,30,1],[1,2,35,2],[2,3,50,4],[3,1,60,0]],'i')
            ids=np.array([3,4,5,6, 3,4,5, 5,4,7, 4,5,7]+[3]*kept,'i')
            p=np.array([0,4,7,10,len(ids)],'i8')
            prev=np.array([-1,-1,-1,0],'i')
            off=np.array([0,0,0,0,4],'i8')
            obs=observations(ctx,p,ids,prev,off)
            self.assertEqual(obs[0,3],kept)
            return features(obs)[0]
        np.testing.assert_allclose(make(1),make(0),atol=2.e-6)

    def test_update_direction_and_null(self):
        ratio=likelihood(np.array([[.7,.2],[.7,.2],[.5,.5]]),np.array([True,False,True]))
        self.assertLess(ratio[0],0.)
        self.assertGreater(ratio[1],0.)
        self.assertEqual(ratio[2],0.)

    def test_fixed_mass_is_preserved(self):
        w=np.array([3,4])
        target=np.array([1.,2.48])
        z=np.array([1.,3.,-7.,7.,11.,12.,1.])
        p=normalized(w,z,target,'cpu')
        np.testing.assert_allclose(np.add.reduceat(p,[0,3]),target,atol=1.e-5)
        shifted=normalized(w,z+np.repeat([12.,-18.],w),target,'cpu')
        np.testing.assert_allclose(p,shifted,atol=3.e-6)
        with self.assertRaises(ValueError):normalized(w,z,w,'cpu')
if __name__=='__main__':unittest.main()
