import unittest
import numpy as np
from scripts.build_exposure import compute
from scripts.pair_interest import preceding_mean
from scripts.pair_route import margins


class PastAudience(unittest.TestCase):
    def test_excludes_current_and_tied_users(self):
        values=np.array([[2.],[4.],[1.],[7.],[5.]])
        key=np.array([20,20,20,40,20])
        time=np.array([3,4,3,1,2])
        x=preceding_mean(key,time,values,1)
        np.testing.assert_allclose(x[:,0],[2.5,2,2.5,0,0])
        np.testing.assert_equal(preceding_mean(key[:1],time[:1],values[:1],30),[[0]])

    def test_affinity_tied_times_and_expiry(self):
        from scripts.build_affinity import aggregate
        ctx=np.zeros((5,4),np.int32)
        ctx[:,2]=[4,2,2,86402,172803]
        ptr=np.arange(6)*2
        ids=np.tile([1,2],5)
        values=np.arange(40).reshape(10,4).astype(np.float32)
        out=aggregate(ctx,ptr,ids,values)
        np.testing.assert_equal(out[:,:4],values)
        np.testing.assert_equal(out[2:6,4:],0)
        np.testing.assert_equal(out[8:,4:],0)
        np.testing.assert_allclose(out[6:8,4:8],3*(values[:2]+values[2:4]+values[4:6])/53)
        np.testing.assert_allclose(out[:2,4:8],3*(values[2:4]+values[4:6])/52)
        np.testing.assert_allclose(out[:2,8:12],3*(values[2:4]+values[4:6])/27)
        np.testing.assert_allclose(out[:-2],aggregate(ctx[:-1],ptr[:-1],ids[:-2],values[:-2]))

    def test_pair_symmetry_and_future_exclusion(self):
        time=86400*np.arange(9,17)
        c=np.tile([1,2],(len(time),1))
        x=np.arange(24).reshape(-1,3)
        cols=['semantic_center_mean','bge_center_mean','subcategory_resid']
        pred=margins(time,c,x,cols)
        np.testing.assert_allclose(pred[:-1],margins(time[:-1],c[:-1],x[:-1],cols))
        np.testing.assert_allclose(-pred,margins(time,c,-x,cols))

    def test_coexposure_order_and_ties(self):
        time=np.array([200,100,100,300])
        ctx=np.column_stack((time,time,time,time))
        ptr=np.arange(0,9,2)
        cand=np.array([1,2,1,2,1,3,2,3])
        x=compute(ctx,ptr,cand,'coexposure')
        np.testing.assert_allclose(x[2:6,0],0)
        np.testing.assert_allclose(x[:2,0],[5/9,5/10])
        np.testing.assert_allclose(x[:-2],compute(ctx[:-1],ptr[:-1],cand[:-2],'coexposure'))
        swap=cand.reshape(-1,2)[:,::-1].flatten()
        np.testing.assert_allclose(x.reshape(-1,2,16)[:,::-1].reshape(-1,16),
                                   compute(ctx,ptr,swap,'coexposure'))

    def test_neighbor_query_removes_the_article_itself(self):
        ctx=np.zeros((4,4),np.int32)
        ctx[:,2]=[3,1,1,4]
        ptr=np.arange(0,9,2)
        cand=np.array([1,2,1,2,1,3,1,2])
        out=compute(ctx,ptr,cand,'neighbors')
        np.testing.assert_equal(out[2:6,:],0)
        # Only the [1,2] slate matches the other article for both queries.
        np.testing.assert_allclose(out[:2,0],np.log1p(.5)/4)
        self.assertGreater(out[0,2],out[1,2])
        np.testing.assert_allclose(out[:-2],compute(ctx[:-1],ptr[:-1],cand[:-2],'neighbors'))
        swapped=cand.reshape(-1,2)[:,::-1].flatten()
        np.testing.assert_allclose(out.reshape(-1,2,16)[:,::-1].reshape(-1,16),
                                   compute(ctx,ptr,swapped,'neighbors'))

    def test_expand_neighbor_weights_preserves_scores(self):
        import torch
        from src.context_ranker import ContextRanker,extend_neighbor_weights
        torch.manual_seed(17)
        x=torch.randn(12,384)
        meta=torch.randint(1,4,(12,5),dtype=torch.int32)
        x[0]=0
        meta[0]=0
        keys=dict(dim=32,history=4,audience=True,coexposure=True,affinity=True)
        old=ContextRanker(x,meta,**keys).eval()
        new=ContextRanker(x,meta,neighbors=True,**keys).eval()
        new.load_state_dict(extend_neighbor_weights(old.state_dict()))
        history=torch.tensor([[0,0,0,0],[0,1,3,2]])
        c=torch.tensor([[1,2,0],[3,4,5]])
        ctx=torch.tensor([[0,0,70000,0],[0,1,80000,3]])
        f=torch.randn(2,3,88)
        torch.testing.assert_close(new(history,c,c!=0,f,ctx),old(history,c,c!=0,f[:,:,:72],ctx))

    def test_coexposure_block_carry(self):
        n=80003
        ctx=np.zeros((n,4),np.int32)
        ctx[:,2]=np.arange(n)+1
        ctx[70000,2]=70000
        ptr=np.arange(n+1)*2
        ids=np.tile([2,3],n)
        ids[2*70000]=1
        ids[2*80000]=1
        stats=compute(ctx,ptr,ids,'coexposure')
        self.assertAlmostEqual(stats[2*80000,13],0)
        self.assertAlmostEqual(stats[2*80000+1,13],np.log1p(9999)/5,places=6)


if __name__=='__main__':
    unittest.main()
