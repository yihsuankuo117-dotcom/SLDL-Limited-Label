"""Core-set / k-center greedy (Sener & Savarese, ICLR 2018): pick a batch that covers the feature space."""
import numpy as np


def _sq_dist_to_set(A, B, chunk=4096):
    """min_j ||A_i - B_j||^2 for every row of A, computed in chunks to save memory."""
    out = np.full(len(A), np.inf, dtype=np.float32)
    a2 = (A * A).sum(1)
    for s in range(0, len(B), chunk):
        Bc = B[s:s + chunk]
        d = a2[:, None] + (Bc * Bc).sum(1)[None, :] - 2.0 * A @ Bc.T
        np.minimum(out, d.min(axis=1), out=out)
    return np.maximum(out, 0.0)


def coreset(model, X_pool, k, rng, X_labeled=None):
    """Core-set via k-center greedy (Sener & Savarese, 2018).

    Ignores the model; repeatedly picks the pool point farthest from everything
    already labeled or picked, so the batch covers the feature space.
    """
    X_pool = np.asarray(X_pool, dtype=np.float32)
    if X_labeled is None or len(X_labeled) == 0:
        dist = np.full(len(X_pool), np.inf, dtype=np.float32)
    else:
        dist = _sq_dist_to_set(X_pool, np.asarray(X_labeled, dtype=np.float32))
    picked = []
    for _ in range(min(k, len(X_pool))):
        i = int(np.argmax(dist)) if np.isfinite(dist).any() else int(rng.integers(len(X_pool)))
        picked.append(i)
        d_new = ((X_pool - X_pool[i]) ** 2).sum(1)
        np.minimum(dist, d_new, out=dist)
    return np.array(picked)
