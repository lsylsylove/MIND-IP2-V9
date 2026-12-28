import unittest
import numpy as np
from scripts.replay_history_v12 import append_clicks
from scripts.temporal_v12 import merge_earlier

class TestHistory(unittest.TestCase):
    def test_click_order_truncation_and_reader_isolation(self):
        ctx=np.array([[1,4,10,1],[2,1,10,2],[3,2,11,1],[4,4,11,1]],dtype='i')
        hist=np.array([[0,0,7],[0,8,9],[0,0,5],[0,0,7]],dtype='i')
        users=np.array([1,4,4,1,1,1])
        t=np.array([3,4,2,1,4,7])
        clicks=np.array([11,13,12,10,14,15])
        new,n=append_clicks(ctx,hist,users,t,clicks)
        np.testing.assert_array_equal(n,[2,4,0,2])
        np.testing.assert_array_equal(new,[[7,12,13],[11,14,15],[0,0,5],[7,12,13]])
        with self.assertRaises(ValueError):append_clicks(ctx,hist,users,t+3,clicks)

    def test_updated_histories_unchanged_and_cutoff(self):
        ctx=np.array([[1,7,15*86400,1],[2,9,15*86400,2],[3,2,15*86400,1]])
        hist=np.array([[0,0,7],[0,5,10],[0,0,3]])
        train=np.array([[0,7,10*86400,1],[1,9,10*86400,1],[2,7,14*86400,1]])
        p=np.array([0,2,4,6])
        cand=np.array([8,9,10,11,12,13])
        y=np.tile([1,0],3)
        x,n,summary=merge_earlier(ctx,hist,train,p,cand,y,12)
        np.testing.assert_array_equal(x,[[0,7,8],[0,5,10],[0,0,3]])
        np.testing.assert_array_equal(n,[1,0,0])
        self.assertEqual(summary,dict(matched=2,supplemented=1,already_updated=1))
        y[-2:]=[0,1]
        np.testing.assert_array_equal(merge_earlier(ctx,hist,train,p,cand,y,12)[0],x)

    def test_signed_pages_and_time_boundary(self):
        from scripts.feedback_v12 import label_matrix
        ctx=np.array([[0,1,10*86400,1],[1,2,12*86400,0],[2,1,14*86400,1]])
        p=np.array([0,3,6,8])
        c=np.array([1,2,3,2,3,4,4,3])
        y=np.array([1,0,0,1,1,0,1,0])
        click,signed=label_matrix(ctx,p,c,y,12,5,3)
        np.testing.assert_array_equal(click.toarray()[1],[0,1,0,0,0])
        np.testing.assert_allclose(signed.toarray()[1],[0,1,-.5,-.5,0])
        np.testing.assert_allclose(signed.toarray()[2],[0,0,1,1,-2])
        y[6:]=[0,1]
        other=label_matrix(ctx,p,c,y,12,5,3)
        for a,b in zip([click,signed],other):
            np.testing.assert_array_equal(a.toarray(),b.toarray())

    def test_profile_adjustment_is_bounded_and_not_inplace(self):
        from scripts.select_v12 import adjust
        z=np.zeros(4,np.float32)
        k=np.array([.8,.4,.3,.2],np.float32)
        a=np.array([1,1,2,-2],np.float32)
        mask=np.array([False,True,True,True])
        x=adjust(z,.75,k,a,mask,.25,.75)
        np.testing.assert_allclose(x,[.05,.4,.425,-.55],atol=1e-7)
        np.testing.assert_array_equal(z,0.)
        with self.assertRaises(ValueError):adjust(z,.75,k,a,mask[:2],.25,.75)
