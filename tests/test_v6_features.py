import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch

from scripts.build_exposure import compute
from scripts.residual_tree import sample, paired_objective, row_auc
from src.slates import Slates, rank_metrics


class RevisitTest(unittest.TestCase):
    def test_no_current_or_future_revisits(self):
        # A prior viewer sees 1 and 2 again. Destination page and tied bystander
        # cannot already know that 3 was omitted. Only the last page can.
        ctx=np.array([[1,1,100,4],[2,1,110,5],[3,2,110,1],[4,3,111,1],[5,1,140,8]],np.int32)
        ids=np.array([1,2,3,1,2,4,1,2,3,1,2,3,1,2,4])
        ptr=3*np.arange(6)
        for name in ['revisit','omission']:
            x=compute(ctx,ptr,ids,name)
            prior=np.zeros((9,15),np.float32)
            if name=='revisit':
                prior[:,1::3]=.5
            np.testing.assert_equal(x[:9,:15],prior)
            np.testing.assert_equal(x[:12],compute(ctx[:4],ptr[:5],ids[:12],name))
            self.assertGreater(x[11,0],0)
            if name=='omission':
                self.assertEqual(x[9,0],0)
                self.assertGreater(x[11,3],0)
            else:
                self.assertLess(x[11,8],x[9,8])
            order=np.array([4,2,0,3,1])
            swapped=compute(ctx[order],ptr,ids.reshape(-1,3)[order,::-1].ravel(),name)
            np.testing.assert_allclose(x.reshape(-1,3,16)[order,::-1],swapped.reshape(-1,3,16))

    def test_selection_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'train'
            root.mkdir()
            for k,x in dict(ctx=np.arange(16).reshape(4,4),hist=np.arange(24).reshape(4,6),
                            ptr=np.array([0,2,5,9,11]),cand=np.arange(11),labels=np.arange(11)%2,
                            exposure=np.arange(176).reshape(11,16),revisit=np.arange(176).reshape(11,16)+4).items():
                np.save(root/f'{k}.npy',x)
            full=Slates(tmp,'train','cpu',revisit=True)
            for rows,kw in [([1,2],dict(row_range=(1,3))),([0,2,3],dict(row_indices=[0,2,3]))]:
                part=Slates(tmp,'train','cpu',revisit=True,**kw)
                a=full.batch(torch.tensor(rows),4)
                b=part.batch(torch.arange(len(rows)),4)
                for j in (2,3,4,5,7):
                    torch.testing.assert_close(a[j],b[j])
                torch.testing.assert_close(a[6][a[2]],b[6][b[2]])
            from src.slates import shard_batches
            batches=list(shard_batches(tmp,'cpu',dict(revisit=True),3,2,128))
            rows=torch.cat([batch[-1][:,0] for batch in batches])
            torch.testing.assert_close(rows.sort().values,full.ctx[:,0])
            with self.assertRaises(ValueError):
                Slates(tmp,'train','cpu',row_indices=[1,1])

    def test_sample_and_gradient(self):
        p=np.array([0,3,6,10])
        y=np.array([0,1,0,1,1,0,0,1,1,0])
        rows=np.array([2,0,1])
        idx=sample(p,y,rows,3,123).reshape(-1,4)
        np.testing.assert_equal(y[idx],np.tile([1,0,0,0],(3,1)))
        self.assertTrue((idx>=p[rows,None]).all() and (idx<p[rows+1,None]).all())
        x=np.random.default_rng(0).normal(size=12)
        z=np.arange(12)*.13
        grad,hess=paired_objective(4,z)(x,None)
        def loss(raw):
            v=(raw+z).reshape(-1,4)
            return np.logaddexp(0,v[:,1:]-v[:,:1]).sum()
        for i,u in enumerate(np.eye(12)*1e-4):
            self.assertAlmostEqual(grad[i],(loss(x+u)-loss(x-u))/.0002,places=6)
            self.assertAlmostEqual(hess[i],(loss(x+u)+loss(x-u)-2*loss(x))/1e-8,places=5)

    def test_auc_matches_reference_with_ties(self):
        rng=np.random.default_rng(123)
        width=rng.integers(2,301,160)
        p=np.r_[0,width.cumsum()]
        score=rng.integers(0,4,p[-1]).astype(np.float32)
        y=rng.integers(0,2,p[-1]).astype(np.int8)
        y[p[:-1]]=1
        y[p[1:]-1]=0
        mask=np.arange(300)<width[:,None]
        pos=np.where(mask,p[:-1,None]+np.arange(300),0)
        expected=rank_metrics(torch.from_numpy(score[pos]),torch.from_numpy((y[pos]>0)&mask),torch.from_numpy(mask))
        np.testing.assert_allclose(row_auc(p,y,score),expected[:,0].numpy(),atol=1e-7)


class TransitionTest(unittest.TestCase):
    def test_no_lookahead_in_pair_counter(self):
        from scripts.pair_revisit import completed_evidence
        t=np.array([9,4,4,3,5])
        key=np.array([11,12,12,11,10])
        sign=np.array([-1,1,1,1,1])
        times=np.array([4,4,5,9,10,10])
        queries=np.array([11,12,12,11,11,13])
        x,n=completed_evidence(t,key,sign,times,queries)
        np.testing.assert_array_equal(x,[1,0,2,1,0,0])
        np.testing.assert_array_equal(n,[1,0,2,1,2,0])

    def test_only_closed_transitions(self):
        from scripts.transition_features import pairs,observations
        from scripts.aggregate_transitions import aggregate
        c=np.array([1,2,3,1,2,4,1,2,3,1,2,3,1,2,3],np.int32)
        p=np.arange(6)*3
        ctx=np.array([[1,10,1,2],[2,10,5,2],[3,12,5,1],[4,13,6,1],[5,13,10,1]])
        ctx[:,2]+=12*86400
        prev,off=pairs(ctx,p)
        np.testing.assert_array_equal(prev,[-1,0,-1,-1,3])
        z=observations(ctx,p,c,prev,off)
        np.testing.assert_array_equal(z[:3,3],[1,1,0])
        np.testing.assert_array_equal(z[:3,9:],0)
        values=np.array([.02,.08,.90,.25,.5,.25],np.float32)
        before=aggregate(ctx,p,c,prev,off,values,11)
        values[:3]=values[:3][::-1]
        alt=aggregate(ctx,p,c,prev,off,values,11)
        np.testing.assert_array_equal(before[:9],alt[:9])
        self.assertGreater(before[11,0],before[9,0])
        self.assertLess(alt[11,0],alt[9,0])
        np.testing.assert_equal(aggregate(ctx,p,c,prev,off,values,12),0)
        ctx[2,1]=10
        ctx[3,1]=10
        prev,off=pairs(ctx,p)
        self.assertEqual(prev[3],-1)

    def test_metrics_match_ties(self):
        from scripts.score_v6 import full_metrics
        from src.submission import ranks_from_scores
        from src.ranking_metrics import score_ranks
        ptr=np.array([0,3,7,9])
        scores=np.array([3,3,1,4,9,8,8,1,1])
        labels=np.array([0,1,0,1,1,1,0,1,0])
        expected=np.stack([score_ranks(labels[i:j],ranks_from_scores(scores[i:j]))
                           for i,j in zip(ptr,ptr[1:])])
        np.testing.assert_allclose(full_metrics(ptr,labels,scores),expected,atol=1e-12)

    def test_double_expansion_preserves_scores(self):
        from src.context_ranker import ContextRanker,extend_neighbor_weights
        torch.manual_seed(55)
        feat=torch.randn(10,384)
        meta=torch.randint(0,4,(10,5))
        opts=dict(dim=32,history=3,slate_attention=True,audience=True,containment=True)
        small=ContextRanker(feat,meta,**opts).eval()
        wide=ContextRanker(feat,meta,revisit=True,omission=True,**opts).eval()
        state=small.state_dict()
        for _ in range(2):
            state=extend_neighbor_weights(state,wide.slate_attention)
        wide.load_state_dict(state)
        c=torch.tensor([[2,1,4],[5,3,0]])
        h=torch.tensor([[0,2,1],[4,5,6]])
        ctx=torch.tensor([[1,5,13,2],[2,6,14,3]])
        ex=torch.rand(2,3,56)
        padded=torch.cat([ex,torch.rand(2,3,32)],-1)
        torch.testing.assert_close(small(h,c,c>0,ex,ctx),wide(h,c,c>0,padded,ctx))
