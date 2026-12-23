import unittest
import numpy as np
from scripts.evaluate_rankings import score_ranks
from src.utils import calculate_single_user_metric


class RankMetricTests(unittest.TestCase):
    def test_rank_metrics_match_reference_on_random_permutations(self):
        rng = np.random.default_rng(7)
        for n in [2, 5, 11, 50]:
            for npos in range(1, n):
                labels = np.zeros(n, dtype=int)
                labels[rng.choice(n, npos, replace=False)] = 1
                ranks = rng.permutation(n) + 1
                expected = calculate_single_user_metric((labels, -ranks))
                np.testing.assert_allclose(score_ranks(labels, ranks), expected, rtol=0, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
