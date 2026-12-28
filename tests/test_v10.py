import unittest
import numpy as np
from scripts.build_v10 import slate


class SlateFeedbackTest(unittest.TestCase):
    def fixture(self):
        ctx=np.array([[1,8,1,6],[2,8,2,6],[3,9,2,0],[4,10,3,6],[5,10,7,6]],np.int32)
        ctx[:,2]+=12*86400
        p=np.arange(0,16,3)
        ids=np.array([1,2,3,2,3,4,1,2,3,1,2,3,3,2,1])
        prev=np.array([-1,0,-1,-1,-1])
        off=np.array([0,0,3,3,3,3])
        return ctx,p,ids,prev,off,np.array([.98,.01,.01]),np.zeros(15)

    def test_alignment_prefix_ties(self):
        data=self.fixture()
        x,p=slate(*data,np.arange(5))
        np.testing.assert_array_equal(x[:9],0)
        self.assertGreater(x[9,3],0.)
        self.assertLess(x[10,3],0.)
        np.testing.assert_allclose(x[9:12],x[12:15][::-1],atol=1e-6)
        data[-1][3:]=100.
        data[2][-1]=1000
        y,_=slate(*data,np.array([2,3]))
        np.testing.assert_array_equal(y,x[6:12])

    def test_invalid_return_and_early_cutoff(self):
        data=self.fixture()
        data[0][0,2]-=86400
        np.testing.assert_array_equal(slate(*data,np.array([3]))[0],0.)
        data[0][1,1]=2
        with self.assertRaises(ValueError):slate(*data,np.arange(5))


class EvaluationTest(unittest.TestCase):
    def test_metrics_match_with_ties_and_multiple_clicks(self):
        from scripts.metrics_v10 import metrics
        from scripts.score_v6 import full_metrics
        rng=np.random.default_rng(77)
        widths=np.array([2,3,11,13,37,96,217,319])
        ptr=np.r_[0,widths.cumsum()]
        y=rng.integers(0,2,size=ptr[-1],dtype=np.int8)
        y[ptr[:-1]]=1
        y[ptr[1:]-1]=0
        z=rng.integers(-3,4,size=len(y)).astype('f')
        np.testing.assert_allclose(metrics(ptr,y,z),full_metrics(ptr,y,z),rtol=0,atol=1.e-12)
        with self.assertRaises(ValueError):metrics(ptr,y,np.full_like(z,np.nan))
        with self.assertRaises(ValueError):metrics(ptr,np.zeros_like(y),z)

    def test_conditional_adjustment(self):
        from scripts.select_v10 import correction
        mask=np.array([True,False,False,True])
        q=np.ones(4,dtype='f')
        delta=correction(q,2*q,np.array([-.3,1.,3.,100.],np.float32),mask,
                         dict(gate=0.,direct=.24,conditional=.5))
        np.testing.assert_allclose(delta,[.33,.48,.48,.6],atol=1.e-7)

    def test_short_list_cutoffs_and_alignment(self):
        from unittest.mock import patch
        from scripts import predict_v10 as predict
        from scripts import gated_v10 as gate
        import tempfile
        from pathlib import Path
        widths=np.array([8,9,10,11])
        p=np.r_[0,widths.cumsum()]
        hist=np.arange(4)
        ix=predict.indices(p,np.array([0,2]))
        np.testing.assert_array_equal(ix,np.r_[0:8,17:27])
        with tempfile.TemporaryDirectory() as temp,patch.object(predict,'CACHE',Path(temp)),patch.object(gate,'CACHE',Path(temp)):
            np.save(Path(temp)/'slate_15.npy',np.zeros((p[-1],20),np.float16))
            a=predict.features(15,np.arange(p[-1]),widths,hist,np.zeros((p[-1],8)))
            b=predict.inputs(15,widths,hist)
            np.testing.assert_array_equal(a[p[:-1],30],[1,1,1,0])
            np.testing.assert_array_equal(b[p[:-1],15],[1,0,0,0])

    def test_past_reader_updates_only_after_return(self):
        from scripts.rolling_v10 import rolling
        ctx=np.array([[1,3,1,5],[2,3,2,5],[3,3,2,5],[4,3,3,5],[5,4,4,1]],np.int32)
        ctx[:,2]+=13*86400
        ids=np.array([1,2,3,4,3,4,3,4,3,4])
        p=np.arange(0,11,2)
        prev=np.array([-1,0,-1,-1,-1])
        off=np.array([0,0,2,2,2,2])
        emb=np.eye(5,128,dtype='f')
        emb[3:5]=emb[1:3]
        args=[ctx,p,ids,prev,off,np.array([.98,.02]),np.zeros(10),emb,np.zeros((5,2)),np.arange(5),13]
        x=rolling(*args)
        np.testing.assert_array_equal(x[:6],0)
        np.testing.assert_array_equal(x[8:],0)
        self.assertGreater(x[6,0],0)
        self.assertLess(x[7,0],0)
        args[6][2:]=500
        np.testing.assert_array_equal(rolling(*args),x)
