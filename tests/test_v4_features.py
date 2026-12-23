import unittest
import numpy as np
import torch
from scripts.build_exposure import compute
from src.context_ranker import ContextRanker,extend_neighbor_weights


class TemporalSlates(unittest.TestCase):
    def test_causal_containment(self):
        ctx=np.zeros((5,4),np.int32)
        ctx[:,2]=[3,1,1,3,4]
        ptr=np.array([0,3,5,7,10,13])
        ids=np.array([1,2,3, 1,2, 1,4, 1,2,3, 2,4,5])
        x=compute(ctx,ptr,ids,'containment')
        np.testing.assert_equal(x[3:7],0)
        np.testing.assert_equal(x[:3],x[7:10])
        # Query without article 2 is {1,3}. Both previous lists match it halfway.
        weight=.5**6
        np.testing.assert_allclose(x[1,1],5*weight/(.30+2*weight),rtol=2e-6)
        self.assertEqual(x[2,8],0)
        np.testing.assert_equal(x[:-3],compute(ctx[:-1],ptr[:-1],ids[:-3],'containment'))

    def test_expiry_and_invariance(self):
        n=8196
        ctx=np.zeros((n,4),np.int32)
        ctx[:,2]=np.arange(n)
        ids=np.tile([1,2],n)
        ptr=2*np.arange(n+1)
        ids[:2]=ids[-2:]=[3,4]
        x=compute(ctx,ptr,ids,'containment')
        np.testing.assert_equal(x[-2:],0)
        self.assertEqual(x[3,8],0)
        self.assertGreater(x[5,8],0)
        self.assertGreater(x[-3,8],x[-3,9])
        self.assertTrue(np.isfinite(x).all())

    def test_readership(self):
        from scripts.build_readership import aggregate
        ctx=np.zeros((5,4),np.int32)
        ctx[:,2]=[20,10,10,5,21621]
        ctx[:,3]=[1,1,1,0,1]
        ptr=np.arange(6)*2
        ids=np.array([1,2,1,3,1,4,1,2,1,2])
        profiles=np.zeros((5,64),np.float32)
        profiles[:,0]=1
        profiles[3]=0
        articles=np.eye(5,64,dtype=np.float32)
        x=aggregate(ctx,ptr,ids,profiles,articles)
        np.testing.assert_equal(x[2:,:15],0)
        np.testing.assert_equal(x[1,:15],0)
        np.testing.assert_allclose(x[0,0],8/np.sqrt(20),rtol=1e-6)
        np.testing.assert_allclose(x[0,1],50/32)
        np.testing.assert_equal(x[:-2],aggregate(ctx[:-1],ptr[:-1],ids[:-2],profiles[:-1],articles))

    def test_pair_loss(self):
        from src.context_ranker import pair_loss
        scores=torch.tensor([[3.,1.,-1.,4.],[1.,-2.,8.,9.]],requires_grad=True)
        y=torch.tensor([[True,False,True,False],[False,True,False,False]])
        mask=torch.tensor([[True]*4,[True,True,False,False]])
        softplus=torch.nn.functional.softplus
        expected=(softplus(torch.tensor([-2.,1.,2.,5.])).mean()+softplus(torch.tensor(3.)))/2
        actual=pair_loss(scores,y,mask)
        torch.testing.assert_close(actual,expected)
        actual.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertTrue((scores.grad[~mask]==0).all())

    def test_set_attention_and_extension(self):
        torch.manual_seed(147)
        vec=torch.randn(23,384)
        meta=torch.randint(1,6,(23,5),dtype=torch.int32)
        vec[0]=0
        meta[0]=0
        kw=dict(history=5,dim=32,audience=True,coexposure=True,affinity=True,neighbors=True)
        old=ContextRanker(vec,meta,**kw).eval()
        new=ContextRanker(vec,meta,containment=True,**kw).eval()
        new.load_state_dict(extend_neighbor_weights(old.state_dict()))
        h=torch.tensor([[0,0,0,0,0],[0,1,3,0,6]])
        c=torch.tensor([[7,2,0,0],[3,4,5,9]])
        mask=c!=0
        ctx=torch.tensor([[1,2,60000,0],[2,5,90000,3]])
        f=torch.randn(2,4,104)
        torch.testing.assert_close(old(h,c,mask,f[:,:,:88],ctx),new(h,c,mask,f,ctx))
        model=ContextRanker(vec,meta,containment=True,slate_attention=True,**kw).eval()
        projected=ContextRanker(vec,meta,containment=True,slate_attention=True,**kw).eval()
        projected.load_state_dict(extend_neighbor_weights(old.state_dict(),projected.slate_attention))
        torch.testing.assert_close(old(h,c,mask,f[:,:,:88],ctx),projected(h,c,mask,f,ctx))
        scores=model(h,c,mask,f,ctx)
        perm=torch.tensor([3,1,0,2])
        torch.testing.assert_close(scores[:,perm],model(h,c[:,perm],mask[:,perm],f[:,perm],ctx))
        torch.testing.assert_close(scores[:1,:2],model(h[:1],c[:1,:2],mask[:1,:2],f[:1,:2],ctx[:1]))
        scores[mask].sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__=='__main__':
    unittest.main()
