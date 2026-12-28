import unittest
import numpy as np
import torch
from unittest.mock import patch
from scripts.interest_v25 import labeled,summarize
from scripts.matched_interest_v26 import Interest
from scripts.compare_v24 import configurations,apply

class TestHistory(unittest.TestCase):
    def test_labeled_click_cutoff(self):
        items={'ctx':np.array([[1,4,13*86400,2],[2,3,11*86400,4],[3,4,10*86400,3],[4,4,9*86400,4]]),
               'ptr':np.arange(0,9,2),'cand':np.arange(10,18),'labels':np.array([1,0,0,1,1,0,1,0])}
        with patch('scripts.interest_v25.load',side_effect=lambda split,k:items[k]):
            a=labeled(np.array([1,3,4,8]),12)
        np.testing.assert_array_equal(a[:,-2:],[[0,0],[0,13],[16,14],[0,0]])
        self.assertFalse(a[:,:-2].any())

    def test_exact_repeats_and_padding(self):
        table=torch.tensor([[0.,1.,.75,.25],[0.,.7,.5,1.]])
        h=torch.tensor([[0,2,3,1],[0,0,0,0]])
        mask=(h!=0)&(h!=torch.tensor([[1],[3]]))
        scores=summarize(table,torch.arange(2),h,mask)
        self.assertFalse(scores[1].any())
        torch.testing.assert_close(scores[0,:2],torch.tensor([.75,.25]))
        self.assertEqual(scores[0,-1],0.)

    def test_local_head_without_training_clicks(self):
        x=torch.randn(4,8,12)
        x[:,:,6:]=0
        _,d=Interest().eval()(x.flatten(1))
        self.assertFalse(d.any())

    def test_v24_release_formula(self):
        w=np.array([3,40,41])
        v=apply(np.ones(84),np.full(84,.25),np.full(84,2.),w,list(configurations())[10])
        np.testing.assert_allclose(v,np.repeat([0.,0.,.1],w))

if __name__=='__main__':unittest.main()
