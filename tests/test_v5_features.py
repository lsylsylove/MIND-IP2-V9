import unittest
import numpy as np
import torch

from scripts.build_overlap import compute
from src.context_ranker import ContextRanker
from src.history_kernel import HistoryKernel


class OverlapTests(unittest.TestCase):
    def test_no_current_or_ties_and_deduplicated_histories(self):
        ctx=np.zeros((6,4),np.int32)
        ctx[:,2]=[10,5,5,1,10,20]
        hist=np.array([[3,3,4],[0,0,3],[0,0,3],[0,0,0],[0,3,4],[0,0,3]])
        ids=np.array([1,2,1,2,3,2,1,2,1,2,2,4])
        ptr=2*np.arange(7)
        x=compute(ctx,ptr,ids,hist)
        np.testing.assert_equal(x[:2],x[8:10])
        np.testing.assert_equal(x[2:8],0)
        np.testing.assert_allclose(x[:2,13],np.log1p([1,2])/5)
        np.testing.assert_equal(x[:-2],compute(ctx[:-1],ptr[:-1],ids[:-2],hist[:-1]))
        np.testing.assert_equal(x.reshape(-1,2,16)[:,::-1].reshape(-1,16),
                                compute(ctx,ptr,ids.reshape(-1,2)[:,::-1].flatten(),hist))

    def test_weighting_reports_nonoverlap(self):
        from scripts.audit_transfer_mix import standardize
        result=standardize(np.array([0,0,1,1]),np.array([0,1,1,1,2]),
                           np.arange(4),np.array([0.,.2,.3,.5]))
        self.assertAlmostEqual(result['coverage'],.8)
        self.assertAlmostEqual(result['weighted_dev_delta'],.325)
        self.assertAlmostEqual(result['effective_rows'],3.2)
        with self.assertRaises(ValueError):
            standardize(np.array([0,0]),np.array([1,1]),np.arange(2),np.ones(2))

    def test_visibility_is_causal(self):
        from scripts.build_exposure import compute as features
        ctx=np.zeros((4,4),np.int32)
        ctx[:,2]=[1,2,2,3]
        ptr=np.array([0,2,5,8,11])
        ids=np.array([1,2,1,2,3,1,2,3,1,4,5])
        x=features(ctx,ptr,ids,'visibility')
        np.testing.assert_array_equal(x[2:5],x[5:8])
        np.testing.assert_allclose(x[:8],0,atol=1e-6)
        self.assertLess(x[8,2],x[9,2])
        np.testing.assert_array_equal(x[:-3],features(ctx[:-1],ptr[:-1],ids[:-3],'visibility'))

    def test_expire_whole_timestamp(self):
        n=24002
        ctx=np.zeros((n,4),np.int32)
        ctx[:,2]=np.arange(n)
        ctx[1,2]=0
        ids=np.tile([3,4],n)
        ids[:4]=[1,2,1,2]
        ids[-4:]=[1,3,2,3]
        hist=np.ones((n,1),np.int32)
        x=compute(ctx,2*np.arange(n+1),ids,hist)
        self.assertAlmostEqual(x[-4,13],np.log1p(2)/5,places=6)
        self.assertEqual(x[-2,13],0)

    def test_widen_pretrained_slate_attention(self):
        from src.context_ranker import extend_neighbor_weights
        torch.manual_seed(77)
        vec=torch.randn(20,384)
        meta=torch.randint(1,4,(20,5),dtype=torch.int32)
        vec[0]=0
        meta[0]=0
        kw=dict(dim=32,history=5,audience=True,coexposure=True,affinity=True,
                neighbors=True,containment=True,slate_attention=True)
        old=ContextRanker(vec,meta,**kw).eval()
        new=ContextRanker(vec,meta,visibility=True,**kw).eval()
        new.load_state_dict(extend_neighbor_weights(old.state_dict(),new.slate_attention))
        h=torch.tensor([[0,0,0,1,2],[0,3,4,5,6]])
        c=torch.tensor([[7,8,0],[9,10,11]])
        ctx=torch.tensor([[1,2,50000,2],[3,4,60000,4]])
        x=torch.randn(2,3,120)
        torch.testing.assert_close(old(h,c,c!=0,x[:,:,:104],ctx),new(h,c,c!=0,x,ctx))

    def test_kernel_and_padding(self):
        torch.manual_seed(19)
        meta=torch.randint(1,5,(15,5),dtype=torch.int32)
        vec=torch.randn(15,384)
        meta[0]=0
        vec[0]=0
        model=ContextRanker(vec,meta,history=5,dim=32,history_kernel=True,
                            audience=True,overlap=True).eval()
        h=torch.tensor([[0]*5,[0,0,1,2,3]])
        c=torch.tensor([[5,6,0],[8,9,7]])
        ctx=torch.tensor([[1,2,100,0],[3,4,200,3]])
        f=torch.randn(2,3,56)
        s,a=model(h,c,c!=0,f,ctx,return_interest=True)
        self.assertTrue(torch.isfinite(s).all())
        torch.testing.assert_close(a[0],torch.zeros(3))
        torch.testing.assert_close(s[:1,:2],model(h[:1],c[:1,:2],c[:1,:2]!=0,f[:1,:2],ctx[:1]))
        perm=torch.tensor([2,0,1])
        torch.testing.assert_close(s[:,perm],model(h,c[:,perm],c[:,perm]!=0,f[:,perm],ctx))
        s.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__=='__main__':
    unittest.main()
