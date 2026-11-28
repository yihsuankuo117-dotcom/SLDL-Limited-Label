"""Random sampling: the baseline every active learning method must beat."""
import numpy as np


def random_sampling(model, X_pool, k, rng, X_labeled=None):
    """Baseline: pick k pool points uniformly at random."""
    return rng.choice(len(X_pool), size=min(k, len(X_pool)), replace=False)
