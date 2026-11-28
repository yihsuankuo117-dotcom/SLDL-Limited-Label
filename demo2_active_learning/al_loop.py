"""The pool-based active learning loop.

    train on labeled set -> score test set -> query k pool points -> "oracle" labels them -> repeat

The oracle is simulated: we already know every label, we just hide them until queried.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from strategies import STRATEGIES


def default_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def run_al(X_train, y_train, X_test, y_test, strategy="entropy",
           n_init=100, batch=100, rounds=20, seed=0, model_fn=default_model,
           verbose=False):
    """Run one active learning experiment.

    Returns
    -------
    curve : DataFrame with one row per round (n_labels, acc, strategy, seed)
    queried : list of index arrays (into X_train), one per round, the points bought that round
    """
    query = STRATEGIES[strategy] if isinstance(strategy, str) else strategy
    name = strategy if isinstance(strategy, str) else strategy.__name__
    rng = np.random.default_rng(seed)

    is_labeled = np.zeros(len(X_train), dtype=bool)
    # the same seed gives every strategy the same starting set -> fair comparison
    is_labeled[np.random.default_rng(seed).choice(len(X_train), n_init, replace=False)] = True

    rows, queried = [], []
    for r in range(rounds + 1):
        lab = np.flatnonzero(is_labeled)
        model = model_fn().fit(X_train[lab], y_train[lab])
        acc = model.score(X_test, y_test)
        rows.append(dict(round=r, n_labels=len(lab), acc=acc, strategy=name, seed=seed))
        if verbose:
            print(f"[{name}] round {r:2d}  labels={len(lab):5d}  test acc={acc:.4f}")
        if r == rounds:
            break
        pool = np.flatnonzero(~is_labeled)
        pick = pool[query(model, X_train[pool], batch, rng, X_labeled=X_train[lab])]
        is_labeled[pick] = True          # the oracle reveals these labels
        queried.append(pick)
    return pd.DataFrame(rows), queried


def labels_to_reach(curves, target_acc):
    """Smallest mean n_labels at which each strategy's mean accuracy reaches target_acc."""
    mean = curves.groupby(["strategy", "n_labels"])["acc"].mean().reset_index()
    out = {}
    for s, g in mean.groupby("strategy"):
        hit = g[g["acc"] >= target_acc]
        out[s] = int(hit["n_labels"].min()) if len(hit) else None
    return pd.Series(out, name=f"labels to reach {target_acc:.0%}")
