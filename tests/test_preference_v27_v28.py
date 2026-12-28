import unittest
import numpy as np
import torch
from scripts.style_v27 import cutoff_rows, features, contrasts
from scripts.fit_style_v27 import user_vector, Response
from scripts.offers_v28 import compress, gather, summaries

class ChoiceTests(unittest.TestCase):
    def test_cutoff(self):
        ctx=np.zeros((4,4),dtype='i')
        ctx[:,2]=[12*86400-1,13*86400-1,13*86400,15*86400-1]
        p=np.array([0,1,4,7,11])
        np.testing.assert_array_equal(cutoff_rows(ctx,p,12),[1])
        np.testing.assert_array_equal(cutoff_rows(ctx,p,14),[1,2,3])
        with self.assertRaises(ValueError):
            cutoff_rows(ctx,p,15)

    def test_features_permutation_and_center(self):
        torch.manual_seed(4)
        w=torch.tensor([2,3])
        style=torch.randn(20,32)
        inp=[torch.tensor([1,3,5,7,9]),torch.randn(5),torch.randn(5,16),torch.randn(5,16)]
        x,p,r=features(None,w,*inp,style)
        for a in [r==0,r==1]:
            torch.testing.assert_close(x[a].mean(0),torch.zeros(64),rtol=0,atol=1.e-6)
            self.assertAlmostEqual(float(p[a].sum()),1.,places=6)
        perm=torch.tensor([1,0,4,2,3])
        b,q,t=features(None,w,*(a[perm] for a in inp),style)
        torch.testing.assert_close(b,x[perm])
        torch.testing.assert_close(q,p[perm])
        torch.testing.assert_close(t,r)

    def test_observed_vs_expected(self):
        w=torch.tensor([3])
        x=torch.tensor([[-2.],[0.],[2.]])
        y=torch.tensor([0.,1.,1.])
        p=torch.tensor([.6,.3,.1])
        r=torch.zeros(3,dtype=torch.long)
        torch.testing.assert_close(contrasts(w,y,x,p,r),torch.tensor([[1.,2.]]))
        with self.assertRaises(ValueError):
            contrasts(w,y*0,x,p,r)

    def test_missing_prior(self):
        u=user_vector(torch.zeros(2,129),torch.ones(128),torch.ones(128))
        a,b,_=Response().eval()(torch.randn(2,64),u)
        self.assertTrue(torch.equal(a+b,torch.zeros(2)))

    def test_earlier_skips(self):
        ids=np.array([41,22,40,5,12,13,76,17,30,10])
        y=np.array([1,0,0,0,1,1,1,0,0,1])
        z=np.array([1.,3.,3.,1.,4.,-2.,0.,-1.,1.,0.])
        p=np.array([0,8,10])
        x,a=compress(p,ids,y,z,np.array([0]))
        np.testing.assert_array_equal(x,[[13,76,41,22,40,5,17]])
        perm=np.r_[np.arange(7,-1,-1),8,9]
        b,c=compress(p,ids[perm],y[perm],z[perm],np.array([0]))
        np.testing.assert_array_equal(x,b)
        np.testing.assert_allclose(a,c)

    def test_isolate_readers(self):
        x=np.arange(1,22).reshape(3,7)
        a,b=gather(np.array([6,1,9]),np.array([1,1,9]),x,x*.2)
        self.assertFalse(a[0].any() or b[0].any())
        np.testing.assert_array_equal(a[1,-2:],x[:2])
        np.testing.assert_array_equal(a[2,-1],x[-1])
        self.assertFalse(a[2,:-1].any())

    def test_exact_duplicates_and_padding(self):
        ids=torch.tensor([[[13,0,0,24,13,0,0]]])
        prob=torch.tensor([[[.5,0,0,.2,.3,0,0]]])
        sim=torch.ones_like(prob)
        v=summaries(sim,ids,prob,torch.tensor([13]))
        self.assertEqual(v[0,1].item(),0.)
        self.assertAlmostEqual(v[0,6].item(),.1,places=6)
        torch.testing.assert_close(summaries(sim,ids*0,prob,torch.tensor([13])),torch.zeros(1,12))

if __name__=='__main__':unittest.main()
