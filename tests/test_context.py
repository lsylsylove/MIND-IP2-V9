import unittest
import numpy as np
import torch
from scripts.build_exposure import compute
from src.slates import rank_metrics
from src.context_ranker import ContextRanker, list_loss
from src.ranking_metrics import score_ranks
from src.submission import ranks_from_scores


class ContextTests(unittest.TestCase):
    def test_exposure_no_lookahead(self):
        # Two simultaneous impressions and an out-of-order future impression.
        times = np.array([400, 100, 100, 401, 91000])
        ctx = np.array([[i, u, t, 0] for i,(u,t) in enumerate(zip([1,1,1,2,1],times))])
        ids = np.array([1,3, 1,2, 1,4, 1,2, 1,3])
        ptr = np.arange(0,11,2)
        stats = compute(ctx,ptr,ids)
        np.testing.assert_array_equal(stats[2:6,:7],0)
        self.assertAlmostEqual(stats[0,0],np.log1p(2)/5,places=6)
        self.assertAlmostEqual(stats[6,0],np.log1p(1)/5,places=6)
        self.assertAlmostEqual(stats[0,14],np.log1p(2),places=6)
        self.assertEqual(stats[6,14],0)
        np.testing.assert_array_equal(stats[8,:5],0)
        np.testing.assert_array_equal(stats[:-2],compute(ctx[:-1],ptr[:-1],ids[:-2]))

    def test_audience_buckets_are_causal(self):
        ctx=np.array([[0,10,100,4],[1,10,140,6],[2,20,140,9],[3,30,21000,3]])
        ptr=np.array([0,2,8,10,12])
        ids=np.array([1,2, 1,3,4,5,6,7, 1,7, 1,9])
        features=compute(ctx,ptr,ids,'audience')
        np.testing.assert_allclose(features[:2],0,atol=1e-6)
        np.testing.assert_allclose(features[2,:11],features[8,:11])
        np.testing.assert_allclose(features[-2,:12],0,atol=1e-6)
        self.assertNotEqual(features[-2,12],0.)
        np.testing.assert_array_equal(features[:-2],compute(ctx[:-1],ptr[:-1],ids[:-2],'audience'))

    def test_depth_excludes_ties_and_expires_old_views(self):
        n=4004
        ctx=np.zeros((n,4),dtype=np.int32)
        ctx[:,2]=np.arange(n)+1
        ctx[1,2]=1
        ptr=np.arange(n+1)*2
        ids=np.tile([3,4],n)
        ids[:4]=[1,2,1,3]
        ids[4]=1
        ids[-2]=1
        x=compute(ctx,ptr,ids,'depth')
        np.testing.assert_array_equal(x[:4],0)
        self.assertAlmostEqual(x[4,15],np.log1p(2)/6,places=6)
        self.assertAlmostEqual(x[-2,15],0,places=6)
        self.assertAlmostEqual(x[-2,31],np.log1p(3)/6,places=6)
        np.testing.assert_array_equal(x[:6],compute(ctx[:3],ptr[:4],ids[:6],'depth'))

    def test_rank_reference(self):
        torch.manual_seed(17)
        x=torch.randint(0,8,(40,35)).float()
        mask=torch.rand_like(x)>.3
        y=(torch.rand_like(x)>.75)&mask
        mask[:,:2]=True
        y[:,0]=True
        y[:,1]=False
        metrics=rank_metrics(x,y,mask)
        for i in range(len(y)):
            rank=ranks_from_scores(x[i,mask[i]].numpy())
            np.testing.assert_allclose(metrics[i].numpy(),score_ranks(y[i,mask[i]].numpy(),rank),atol=2e-7)

    def test_no_order_or_padding_leakage(self):
        torch.manual_seed(3)
        features=torch.randn(20,384)
        meta=torch.randint(1,4,(20,5),dtype=torch.int32)
        meta[0]=0
        features[0]=0
        model=ContextRanker(features,meta,history=4,dim=32).eval()
        history=torch.tensor([[0,0,0,0],[0,0,1,2]])
        items=torch.tensor([[5,6,7,0],[3,4,9,10]])
        mask=items!=0
        ctx=torch.tensor([[1,23,7200,0],[2,56,14400,2]])
        x=torch.rand(2,4,16)
        scores=model(history,items,mask,x,ctx)
        perm=torch.tensor([2,1,3,0])
        other=model(history,items[:,perm],mask[:,perm],x[:,perm],ctx)
        torch.testing.assert_close(other,scores[:,perm])
        torch.testing.assert_close(scores[:1,:3],model(history[:1],items[:1,:3],mask[:1,:3],x[:1,:3],ctx[:1]))
        y=torch.tensor([[1,0,0,0],[0,1,0,1]],dtype=torch.bool)
        loss=list_loss(scores,y,mask)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        expected=[]
        for row,l,m in zip(scores,y,mask):
            expected.append(torch.stack([torch.log1p((row[m&~l]-p).exp().sum()) for p in row[l]]).mean())
        torch.testing.assert_close(loss,torch.stack(expected).mean())


if __name__=='__main__':
    unittest.main()
