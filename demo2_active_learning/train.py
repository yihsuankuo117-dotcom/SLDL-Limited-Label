"""Demo 2 entry point: run every strategy x seed and save the learning curves.

Examples
--------
    python demo2_active_learning/train.py                      # CIFAR-10 features, full setting
    python demo2_active_learning/train.py --dataset digits \
        --n-init 20 --batch 10 --rounds 15 --out demo2_active_learning/results/curves_digits.csv   # 30-second smoke test
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from al_loop import run_al  # noqa: E402
from utils.data import DEFAULT_FEATURES, load_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "digits"])
    ap.add_argument("--features", default=str(DEFAULT_FEATURES))
    ap.add_argument("--strategies", nargs="+", default=["random", "entropy", "margin", "coreset"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-init", type=int, default=50)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=39)   # 50, 100, ..., 250, ..., 2000 labels
    ap.add_argument("--out", default=str(HERE / "results" / "curves_cifar10.csv"))
    args = ap.parse_args()

    X_tr, y_tr, X_te, y_te = load_dataset(args.dataset, args.features)
    print(f"{args.dataset}: pool={X_tr.shape}, test={X_te.shape}")

    curves = []
    for s in args.strategies:
        for seed in range(args.seeds):
            t = time.time()
            df, _ = run_al(X_tr, y_tr, X_te, y_te, strategy=s, n_init=args.n_init,
                           batch=args.batch, rounds=args.rounds, seed=seed)
            curves.append(df)
            print(f"{s:>16s} seed {seed}: final acc {df.acc.iloc[-1]:.4f} ({time.time() - t:.1f}s)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(curves, ignore_index=True).to_csv(out, index=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
