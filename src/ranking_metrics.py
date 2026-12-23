"""Metrics for complete MIND impression rank permutations."""
import numpy as np


def score_ranks(labels, ranks):
    labels = np.asarray(labels, dtype=np.int64)
    ranks = np.asarray(ranks, dtype=np.int64)
    positive = ranks[labels == 1]
    npos, nneg = len(positive), len(labels) - len(positive)
    auc = ((len(labels) - positive).sum() - npos * (npos - 1) / 2) / (npos * nneg) if npos and nneg else np.nan
    if not npos:
        return np.array([auc, np.nan, np.nan, np.nan])
    discounts = 1 / np.log2(positive + 1)
    ideal = np.cumsum(1 / np.log2(np.arange(1, 11) + 1))
    return np.array([auc, (1 / positive).mean(),
                     discounts[positive <= 5].sum() / ideal[min(npos, 5) - 1],
                     discounts[positive <= 10].sum() / ideal[min(npos, 10) - 1]])

