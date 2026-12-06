"""Query strategies for pool-based active learning.

Every strategy has the same signature:

    strategy(model, X_pool, k, rng, X_labeled=None) -> indices into X_pool (length k)

`model` is a fitted sklearn classifier with `predict_proba`.
"""
from .badge import badge
from .coreset import coreset
from .random_sampling import random_sampling
from .uncertainty_sampling import entropy, least_confidence, margin

STRATEGIES = {
    "random": random_sampling,
    "least_confidence": least_confidence,
    "margin": margin,
    "entropy": entropy,
    "coreset": coreset,
    "badge": badge,
}
