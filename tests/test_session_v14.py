import unittest
import numpy as np
from scripts.session_v14 import previous, session

class SessionFeatures(unittest.TestCase):
    def test_previous_excludes_ties_and_future(self):
        ctx=np.array([[0,1,10,0],[1,1,20,0],[2,1,20,0],[3,1,30,0],[4,2,15,0]])
        np.testing.assert_array_equal(previous(ctx),[-1,-1,-1,-1,-1])
        ctx[2,2]=25
        np.testing.assert_array_equal(previous(ctx),[-1,0,1,2,-1])

    def test_future_prefix_and_repeated_items(self):
        ctx=np.array([[0,1,10,1],[1,1,20,1],[2,1,30,1]])
        p=np.array([0,2,4,6]);c=np.array([1,2,2,3,3,4])
        prev=previous(ctx);off=np.array([0,0,2,4])
        prob=np.array([.8,.2,.3,.7],dtype='f')
        z=np.array([.1,.2,.3,.4,.5,.6],dtype='f')
        v=np.zeros((5,128),dtype='f');v[:,:5]=np.eye(5)
        meta=np.zeros((5,2),dtype='i')
        a=session(ctx,p,c,prev,prev,off,prob,z,v,meta,np.array([1]))
        prob[2:]=.9;z[4:]=99
        b=session(ctx,p,c,prev,prev,off,prob,z,v,meta,np.array([1]))
        np.testing.assert_array_equal(a,b)
        self.assertEqual(a[0,0],1)
        self.assertEqual(a[1,0],0)
        self.assertTrue(np.isfinite(a).all())
        with self.assertRaises(ValueError):
            session(ctx,p,c,prev,np.array([-1,2,1]),off,prob,z,v,meta,np.array([1]))
