"""BADGE (Ash et al., ICLR 2020): Batch Active learning by Diverse Gradient Embeddings.

Uncertainty + diversity in one step:
  1. For every pool point, take the gradient of the cross-entropy loss w.r.t. the last
     layer's weights, using the model's own prediction as the (hypothetical) label:
         g(x) = (p(x) - onehot(argmax p(x)))  outer  [x, 1]
     Its norm is large when the model is unsure, its direction says *what kind* of point it is.
  2. Pick the batch with k-means++ seeding on these embeddings, so the chosen points are
     both uncertain (large norm) and different from each other (spread out).

Our model is StandardScaler + LogisticRegression, so the "last layer" is the logistic regression
itself and x is the standardized feature vector. The embedding has C * (d + 1) dims (10 * 513 here),
too large to build for the whole pool, so distances are computed with the identity
    ||a (x) u - b (x) v||^2 = |a|^2 |u|^2 + |b|^2 |v|^2 - 2 (a . b)(u . v)
without ever forming the outer products.
"""
import numpy as np


def _split_model(model):
    """(feature transform, final classifier) for a sklearn Pipeline or a bare classifier."""
    if hasattr(model, "steps") and len(model.steps) > 1:
        return model[:-1].transform, model[-1]
    return (lambda X: X), model


def badge(model, X_pool, k, rng, X_labeled=None):
    """BADGE: k-means++ seeding on last-layer gradient embeddings (Ash et al., 2020)."""
    transform, _ = _split_model(model)
    p = model.predict_proba(X_pool).astype(np.float64)
    A = p.copy()
    A[np.arange(len(p)), p.argmax(1)] -= 1.0                       # p - onehot(y_hat)
    U = np.asarray(transform(X_pool), dtype=np.float64)
    U = np.hstack([U, np.ones((len(U), 1))])                       # + bias term
    a2, u2 = (A * A).sum(1), (U * U).sum(1)
    norm2 = a2 * u2                                                # ||g||^2

    k = min(k, len(X_pool))
    first = int(np.argmax(norm2))                                  # start from the largest gradient
    picked = [first]
    dist = np.maximum(norm2 + norm2[first] - 2.0 * (A @ A[first]) * (U @ U[first]), 0.0)
    for _ in range(k - 1):
        if dist.sum() <= 0:                                        # every point already covered
            rest = np.setdiff1d(np.arange(len(X_pool)), picked)
            picked.extend(rng.choice(rest, k - len(picked), replace=False).tolist())
            break
        c = int(rng.choice(len(X_pool), p=dist / dist.sum()))      # k-means++: P(x) ~ D(x)^2
        picked.append(c)
        d_new = np.maximum(norm2 + norm2[c] - 2.0 * (A @ A[c]) * (U @ U[c]), 0.0)
        np.minimum(dist, d_new, out=dist)
        dist[picked] = 0.0
    return np.array(picked)
