import unittest
import numpy as np
from scripts.center_response_v16 import center

class CenteringTest(unittest.TestCase):
    def test_same_timestamp_and_boundaries(self):
        t=12*86400
        ctx=np.array([[1,1,t+1],[2,1,t],[3,2,t],[4,3,t+2]])
        p=np.array([0,3,6,9,11])
        c=np.array([1,2,3,1,2,3,2,4,1,1,2])
        raw=np.ones((len(c),4),'f')
        a=center(ctx,p,c,raw)
        np.testing.assert_array_equal(a[3:9],1.)
        np.testing.assert_allclose(a[:3,0],[25/27,25/27,25/26])
        np.testing.assert_array_equal(a[9:],0.)
        raw[:3]*=3
        b=center(ctx,p,c,raw)
        np.testing.assert_array_equal(b[3:],a[3:])
        ctx[0,2]+=86400
        with self.assertRaises(ValueError):center(ctx,p,c,raw)
