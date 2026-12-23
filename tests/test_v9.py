import unittest
import numpy as np
from scripts.reader_response_v9 import response


class ResponseTest(unittest.TestCase):
    def fixture(self):
        ctx=np.array([[1,12,1],[2,12,2],[3,22,2],[4,22,3],[5,3,3]],dtype=np.int32)
        ctx[:,2]+=12*86400
        p=np.arange(0,11,2)
        c=np.tile([1,2],5)
        prev=np.array([-1,0,-1,-1,-1])
        off=np.array([0,0,2,2,2,2])
        prob=np.array([.95,.05])
        neural=np.zeros(10)
        profile=np.zeros((5,160),np.float32)
        profile[:4,0]=1
        profile[4,0]=-1
        return ctx,p,c,prev,off,prob,neural,profile

    def test_time_and_personalization(self):
        data=self.fixture()
        a=response(*data,np.arange(5))
        np.testing.assert_array_equal(a[:6],0)
        self.assertGreater(a[6,0],0)
        self.assertLess(a[7,0],0)
        np.testing.assert_allclose(a[6:8],-a[8:10])
        data[6][2:]=100
        data[7][1]=.5
        np.testing.assert_array_equal(response(*data,np.array([2,4])),a[[4,5,8,9]])
        data[0][0,2]-=86400
        np.testing.assert_array_equal(response(*data,np.arange(5)),0)

    def test_reject_invalid_time_reader_and_indices(self):
        data=self.fixture()
        with self.assertRaises(ValueError):response(*data,np.array([2,1]))
        data[0][1,1]=11
        with self.assertRaises(ValueError):response(*data,np.arange(5))
        data=self.fixture()
        data[0][0,2]=data[0][1,2]
        with self.assertRaises(ValueError):response(*data,np.arange(5))


class PastClickTest(unittest.TestCase):
    def test_cutoff_and_reader_isolation(self):
        from unittest.mock import patch
        from scripts import past_clicks_v9 as mod
        import tempfile
        from pathlib import Path
        ctx=np.array([[0,1,12*86400,1],[1,1,13*86400,1],[2,1,14*86400,1],[3,2,14*86400,1]],np.int32)
        inputs=dict(ctx=ctx,ptr=np.arange(0,9,2,dtype=np.int64),
                    cand=np.array([1,2,2,3,3,1,3,1],np.int32),labels=np.tile([1,0],4))
        with tempfile.TemporaryDirectory() as temp,patch.object(mod,'OUT',Path(temp)),patch.object(mod,'load',side_effect=lambda s,k:inputs[k]):
            np.save(Path(temp)/'meta.npy',np.array([[0,0],[1,1],[2,2],[1,1]],np.int32))
            vec=np.eye(4,128,dtype='f')
            vec[3]=vec[1]
            rows=np.array([2,3])
            x=mod.features('train',rows,12,vec)
            np.testing.assert_array_equal(x[2:],0)
            self.assertGreater(x[0,1],0)
            self.assertEqual(x[1,7],1)
            self.assertEqual(x[1,0],0)
            inputs['labels'][2:]=1-inputs['labels'][2:]
            np.testing.assert_array_equal(x,mod.features('train',rows,12,vec))
            with self.assertRaises(ValueError):mod.features('train',rows,14,vec)

    def test_combination_preserves_pairs(self):
        from scripts.fit_v9 import combine
        z=np.zeros(5,np.float32)
        x=combine(z,np.array([False,False,True,True,True]),np.ones((5,18)),np.ones(5),np.ones(5),.3,1.,.4)
        np.testing.assert_allclose(x,[0.,0.,1.7,1.7,1.7])
        np.testing.assert_array_equal(z,0)
