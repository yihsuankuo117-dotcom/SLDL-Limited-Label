"""Shared helpers for query strategies."""
import numpy as np


def _top_k(scores, k):
    """Indices of the k largest scores (unordered)."""
    k = min(k, len(scores))
    return np.argpartition(-scores, k - 1)[:k]
