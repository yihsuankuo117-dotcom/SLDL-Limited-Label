"""Loading the datasets used in the demo."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]   # repo root (sldl-limited-labels/)
DEFAULT_FEATURES = ROOT / "data" / "cifar10_resnet18.npz"

CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]


def load_features(path=DEFAULT_FEATURES):
    """Pre-extracted CIFAR-10 features (see active_learning/scripts/extract_features.py)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python active_learning/scripts/extract_features.py` "
            "or `git pull` to get the feature file that ships with the repo (see active_learning/README.md).")
    d = np.load(path)
    return (d["X_train"].astype(np.float32), d["y_train"].astype(np.int64),
            d["X_test"].astype(np.float32), d["y_test"].astype(np.int64))


def load_digits_split(seed=0):
    """sklearn's 8x8 digits: tiny, ships with sklearn, used for smoke tests."""
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    X, y = load_digits(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    return X_tr.astype(np.float32), y_tr, X_te.astype(np.float32), y_te


def load_dataset(name="cifar10", path=DEFAULT_FEATURES):
    if name == "cifar10":
        return load_features(path)
    if name == "digits":
        return load_digits_split()
    raise ValueError(f"unknown dataset {name!r}")
