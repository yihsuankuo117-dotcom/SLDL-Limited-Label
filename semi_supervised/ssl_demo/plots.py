"""Plots shared by scripts/plot_results.py and the notebook."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS = {"supervised": "Supervised only", "pseudo_label": "Pseudo-Label", "fixmatch": "FixMatch"}
COLORS = {"supervised": "#7f7f7f", "pseudo_label": "#1f77b4", "fixmatch": "#d62728"}
ORDER = ["supervised", "pseudo_label", "fixmatch"]


def load_runs(results_dir, num_labels=250, seed=0):
    """{method: {"eval": DataFrame, "train": DataFrame, "pred": npz or None}} for runs that exist."""
    runs = {}
    for m in ORDER:
        d = Path(results_dir) / f"{m}_{num_labels}_seed{seed}"
        if not (d / "eval_log.csv").exists():
            continue
        ev = pd.read_csv(d / "eval_log.csv").drop_duplicates("step", keep="last").sort_values("step")
        tr = pd.read_csv(d / "train_log.csv").drop_duplicates("step", keep="last").sort_values("step")
        pred = np.load(d / "predictions.npz") if (d / "predictions.npz").exists() else None
        runs[m] = {"eval": ev, "train": tr, "pred": pred}
    return runs


def plot_accuracy(runs, ax=None, paper_ref=True):
    ax = ax or plt.gca()
    for m, r in runs.items():
        ev = r["eval"]
        ax.plot(ev.step, ev.test_acc_ema * 100, color=COLORS[m], lw=2,
                label=f"{LABELS[m]} ({ev.test_acc_ema.iloc[-1]:.1%})")
    if paper_ref:
        ax.axhline(94.93, ls=":", color=COLORS["fixmatch"], alpha=.6)
        ax.text(ax.get_xlim()[0], 95.5, "FixMatch paper, 2^20 steps: 94.93%", fontsize=8,
                color=COLORS["fixmatch"])
    ax.set(xlabel="training step", ylabel="test accuracy (%)", ylim=(10, 100),
           title="CIFAR-10, 250 labels: test accuracy (EMA model)")
    ax.grid(alpha=.3)
    ax.legend(loc="lower right")
    return ax


def plot_pseudo_label_quality(runs, axes=None):
    """Left: how many unlabeled images pass the threshold. Right: how often those pseudo-labels are right."""
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for m, r in runs.items():
        if m == "supervised":
            continue
        ev = r["eval"]
        axes[0].plot(ev.step, ev.unl_conf_rate * 100, color=COLORS[m], lw=2, label=LABELS[m])
        axes[1].plot(ev.step, ev.unl_conf_acc * 100, color=COLORS[m], lw=2, label=LABELS[m])
    axes[0].set(xlabel="training step", ylabel="%", ylim=(0, 100),
                title="unlabeled images with confidence >= tau")
    axes[1].set(xlabel="training step", ylabel="%", ylim=(0, 100),
                title="accuracy of those pseudo-labels")
    for a in axes:
        a.grid(alpha=.3)
        a.legend(loc="lower right")
    return axes


def results_table(runs):
    rows = []
    for m, r in runs.items():
        ev = r["eval"]
        rows.append({"method": LABELS[m], "steps": int(ev.step.iloc[-1]),
                     "test acc (EMA, final)": f"{ev.test_acc_ema.iloc[-1]:.2%}",
                     "test acc (best)": f"{ev.test_acc_ema.max():.2%}",
                     "unlabeled conf. rate": "-" if m == "supervised" else f"{ev.unl_conf_rate.iloc[-1]:.1%}",
                     "pseudo-label acc": "-" if m == "supervised" else f"{ev.unl_conf_acc.iloc[-1]:.1%}"})
    return pd.DataFrame(rows).set_index("method")
