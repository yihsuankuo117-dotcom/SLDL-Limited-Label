"""Make the comparison figures from results/ (no GPU needed).

    python scripts/plot_results.py                 # -> results/figures/*.png + summary table
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from ssl_demo.plots import load_runs, plot_accuracy, plot_pseudo_label_quality, results_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--num-labels", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    runs = load_runs(a.results, a.num_labels, a.seed)
    if not runs:
        sys.exit(f"no runs found in {a.results}")
    fig_dir = Path(a.results) / "figures"
    fig_dir.mkdir(exist_ok=True)
    plt.figure(figsize=(7, 4.5))
    plot_accuracy(runs)
    plt.tight_layout()
    plt.savefig(fig_dir / "accuracy_curves.png", dpi=150)
    plot_pseudo_label_quality(runs)
    plt.tight_layout()
    plt.savefig(fig_dir / "pseudo_label_quality.png", dpi=150)
    tab = results_table(runs)
    print(tab.to_string())
    try:
        text = tab.to_markdown()
    except ImportError:          # pandas needs `tabulate` for markdown
        text = tab.to_string()
    (fig_dir / "summary.md").write_text(text + "\n")
    print("figures ->", fig_dir)


if __name__ == "__main__":
    main()
