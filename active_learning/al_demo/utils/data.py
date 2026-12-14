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


CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"


def load_cifar10_images(data_dir=ROOT / "data"):
    """CIFAR-10 training images as uint8 [50000, 32, 32, 3] plus labels, in the same order as the
    feature file (both follow torchvision's order: data_batch_1 ... data_batch_5).

    Only used to *show* images; no PyTorch needed. Reads `data_dir/cifar-10-batches-py/`, the same
    folder torchvision (and Demo 1) uses; downloads it (~170 MB) on first use if it is missing.
    """
    import pickle
    import tarfile
    import urllib.request
    folder = Path(data_dir) / "cifar-10-batches-py"
    if not folder.exists():
        Path(data_dir).mkdir(parents=True, exist_ok=True)
        tar = Path(data_dir) / "cifar-10-python.tar.gz"
        if not tar.exists():
            print(f"downloading CIFAR-10 (~170 MB) to {tar} ...")
            urllib.request.urlretrieve(CIFAR10_URL, tar)
        with tarfile.open(tar) as f:
            try:
                f.extractall(data_dir, filter="data")     # safe extraction (Python >= 3.10.12 / 3.11.4)
            except TypeError:                             # older Python without the filter argument
                f.extractall(data_dir)
    xs, ys = [], []
    for i in range(1, 6):
        with open(folder / f"data_batch_{i}", "rb") as f:
            d = pickle.load(f, encoding="latin1")
        xs.append(d["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
        ys.append(np.asarray(d["labels"], dtype=np.int64))
    return np.concatenate(xs), np.concatenate(ys)


def load_dataset(name="cifar10", path=DEFAULT_FEATURES):
    if name == "cifar10":
        return load_features(path)
    if name == "digits":
        return load_digits_split()
    raise ValueError(f"unknown dataset {name!r}")
