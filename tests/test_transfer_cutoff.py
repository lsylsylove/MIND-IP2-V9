import unittest
import numpy as np
from scripts.verify_transfer_cutoff import unseen_at_fit


class TestNovelty(unittest.TestCase):
    def setUp(self):
        self.args=tuple(map(np.array,[[1,2],[0,2,4],[1,2,3,4],[4,6,7],[0,3,6,8],[1,3,5,1,5,6,1,8]]))

    def test_earlier_reference_rejected(self):
        with self.assertRaisesRegex(ValueError,'precedes'):
            unseen_at_fit(*self.args,cutoff=1,fit_end=2)

    def test_exact_half_is_not_majority(self):
        cold=unseen_at_fit(*self.args,cutoff=2,fit_end=2)
        np.testing.assert_array_equal(cold,[False,True,False])

    def test_tied_query_rejected(self):
        with self.assertRaisesRegex(ValueError,'later'):
            unseen_at_fit(*self.args,cutoff=4,fit_end=2)
