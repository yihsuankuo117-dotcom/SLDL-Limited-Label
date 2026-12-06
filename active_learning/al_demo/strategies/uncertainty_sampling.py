"""Uncertainty sampling (Lewis & Gale, 1994): ask about the points the model is least sure of."""
import numpy as np


from .base import _top_k
from .random_sampling import random_sampling


def least_confidence(model, X_pool, k, rng, X_labeled=None):
    """Uncertainty sampling: 1 - max_c p(c|x). Lewis & Gale (1994)."""
    p = model.predict_proba(X_pool)
    return _top_k(1.0 - p.max(axis=1), k)


def margin(model, X_pool, k, rng, X_labeled=None):
    """Uncertainty sampling: small gap between the top-2 classes = uncertain."""
    p = np.sort(model.predict_proba(X_pool), axis=1)
    if p.shape[1] < 2:
        return random_sampling(model, X_pool, k, rng)
    return _top_k(-(p[:, -1] - p[:, -2]), k)


def entropy(model, X_pool, k, rng, X_labeled=None):
    """Uncertainty sampling: Shannon entropy of the predicted distribution."""
    p = model.predict_proba(X_pool)
    h = -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=1)
    return _top_k(h, k)
