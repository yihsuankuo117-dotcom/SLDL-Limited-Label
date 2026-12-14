"""Plots for the demo notebook."""
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"random": "#7f7f7f", "least_confidence": "#ff7f0e", "margin": "#2ca02c",
          "entropy": "#1f77b4", "coreset": "#9467bd", "badge": "#d62728"}


def plot_curves(curves, ax=None, title="Test accuracy vs. labeling budget"):
    """Mean ± std over seeds, one line per strategy."""
    ax = ax or plt.subplots(figsize=(7, 4.5))[1]
    for s, g in curves.groupby("strategy"):
        stats = g.groupby("n_labels")["acc"].agg(["mean", "std"]).reset_index()
        c = COLORS.get(s)
        ax.plot(stats["n_labels"], stats["mean"], label=s, color=c, lw=2)
        ax.fill_between(stats["n_labels"], stats["mean"] - stats["std"].fillna(0),
                        stats["mean"] + stats["std"].fillna(0), color=c, alpha=0.15)
    ax.set_xlabel("number of labeled examples")
    ax.set_ylabel("test accuracy")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    return ax


def plot_gap_vs_random(curves, ax=None, strategies=None, title="Accuracy gain over random sampling"):
    """Accuracy minus random's accuracy, paired by seed (same seed = same initial labels),
    mean ± std over seeds. Above 0 = better than random."""
    ax = ax or plt.subplots(figsize=(7, 4))[1]
    wide = curves.pivot_table(index=["seed", "n_labels"], columns="strategy", values="acc")
    for s in strategies or [c for c in wide.columns if c != "random"]:
        if s == "random" or s not in wide:
            continue
        gap = ((wide[s] - wide["random"]) * 100).groupby("n_labels").agg(["mean", "std"])
        c = COLORS.get(s)
        ax.plot(gap.index, gap["mean"], label=s, color=c, lw=2)
        ax.fill_between(gap.index, gap["mean"] - gap["std"].fillna(0), gap["mean"] + gap["std"].fillna(0),
                        color=c, alpha=0.15)
    ax.axhline(0, c="k", lw=1)
    ax.set_xlabel("number of labeled examples")
    ax.set_ylabel("accuracy − random (percentage points)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    return ax


def plot_query_classes(y_train, queried_by_strategy, class_names=None, ax=None):
    """How many queried examples fell in each class, per strategy."""
    ax = ax or plt.subplots(figsize=(11, 4))[1]
    n_cls = int(y_train.max()) + 1
    names = list(queried_by_strategy)
    w = 0.8 / len(names)
    for j, s in enumerate(names):
        idx = np.concatenate(queried_by_strategy[s])
        counts = np.bincount(y_train[idx], minlength=n_cls)
        ax.bar(np.arange(n_cls) + j * w, counts, width=w, label=s, color=COLORS.get(s))
    ax.set_xticks(np.arange(n_cls) + 0.4 - w / 2)
    ax.set_xticklabels(class_names or range(n_cls), rotation=30)
    ax.set_ylabel("# queried")
    ax.set_title("Which classes did each strategy ask about?")
    ax.legend(ncol=3, fontsize=9)
    return ax
