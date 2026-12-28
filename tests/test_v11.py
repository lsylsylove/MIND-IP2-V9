import unittest
import torch
import numpy as np
from scripts.collaborative_v11 import matrix,normalized,project
from scripts.train_v11 import Reader
from scripts.select_v11 import adjustment
from scripts.predict_v10 import indices
from scripts.metrics_v10 import metrics
from scripts.residual_tree import row_auc

class TestV11(unittest.TestCase):
    def test_binary_edges_and_padding(self):
        h=np.array([[0,0,0],[0,1,1],[1,3,4]])
        x=matrix(h,5)
        self.assertEqual(x.nnz,4)
        a,cnt=normalized(x)
        np.testing.assert_array_equal(cnt,[0,2,0,1,1])
        self.assertAlmostEqual(float(a[1,1]),1/np.sqrt(4*32),places=6)
        features=project(torch.tensor([[0.]*127,[1.]*127]),torch.zeros(127)+.2,torch.ones(127))
        self.assertEqual(features.shape,(2,160))
        self.assertEqual(features[0].abs().sum().item(),0.)
        for k in (features[1,:64],features[1,64:96],features[1,96:]):
            self.assertAlmostEqual(float(k.norm()),1.,places=6)

    def test_antisymmetric_and_no_evidence(self):
        net=Reader(torch.ones(24)).eval()
        x=torch.randn(100,24)
        y=x.clone()
        y[:,:18]*=-1
        torch.testing.assert_close(net(x),-net(y),rtol=0,atol=0)
        y[:,:18]=0
        torch.testing.assert_close(net(y),torch.zeros(100),rtol=0,atol=0)

    def test_cold_routing_and_scatter(self):
        ptr=np.array([0,3,5,6,10,13])
        rows=np.array([0,3])
        ix=indices(ptr,rows)
        np.testing.assert_array_equal(ix,[0,1,2,6,7,8,9])
        mask=np.repeat([False,True],np.diff(ptr)[rows])
        a=adjustment(np.array([1,-1,0,1,0,-1,.25],dtype='f'),mask,.35,.8)
        np.testing.assert_allclose(a,[.35,-.35,0,.55,0,-.55,.2])
        with self.assertRaises(ValueError):
            adjustment(np.array([np.nan]),np.array([False]),.35,.8)
        with self.assertRaises(ValueError):
            adjustment(np.array([1.]),mask,.35,.8)

    def test_repeated_scores_use_original_order(self):
        p=np.array([0,3,7,9])
        z=np.array([0,1,0,1,1,2,3,0,0],dtype='f')
        y=np.array([1,0,0,0,1,0,1,1,0])
        np.testing.assert_allclose(metrics(p,y,z)[:,0],row_auc(p,y,z))
