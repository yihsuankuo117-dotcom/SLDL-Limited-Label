"""Train one method on CIFAR-10 with 250 labels.

    python scripts/train.py --method fixmatch                 # default 2**16 steps
    python scripts/train.py --method pseudo_label
    python scripts/train.py --method supervised
    python scripts/train.py --method fixmatch --iters 200 --eval-every 100 --synthetic --workers 0
                                                             # 1-minute code check, no dataset needed

Outputs go to results/<method>_<labels>_seed<seed>/ :
    config.json, train_log.csv, eval_log.csv, final.json, predictions.npz   (small, commit these)
    last.pt, model_ema.pt                                                    (weights, not in git)
Re-running the same command resumes from last.pt if the run was interrupted.
"""
import argparse
import sys
from dataclasses import fields
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from ssl_demo.train import METHODS, Config, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=METHODS, required=True)
    defaults = Config()
    for f in fields(Config):
        if f.name == "method":
            continue
        flag = "--" + f.name.replace("_", "-")
        d = getattr(defaults, f.name)
        if isinstance(d, bool):
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=d)
        else:
            ap.add_argument(flag, type=type(d), default=d)
    args = ap.parse_args()
    if not args.out_dir:
        args.out_dir = str(HERE / ("results_synthetic" if args.synthetic else "results"))
    train(Config(**vars(args)))


if __name__ == "__main__":
    main()
