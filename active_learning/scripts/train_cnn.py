"""Active learning on CIFAR-10 images, retraining a small CNN FROM SCRATCH every round.

This is a separate variant of scripts/train.py (which uses frozen ResNet-18 features + logistic
regression). Here nothing is pre-trained: each round a fresh CNN is trained on the labeled images
only, then used to score the pool.

The same 6 query strategies from al_demo/strategies/ are reused unchanged. The trick: after
training, every image is passed through the CNN once to get

    E = penultimate embedding (128-d)        and       the last linear layer W, b

and the strategies receive E as "X" plus a tiny model whose predict_proba(E) = softmax(E W^T + b),
which is exactly the CNN's own output. Therefore
  * least_confidence / margin / entropy use the CNN's softmax probabilities,
  * coreset runs k-center greedy on the CNN's penultimate embeddings,
  * badge uses the CNN's last-layer gradient embeddings (p - onehot(y_hat)) (x) [e, 1],
as in Sener & Savarese (2018) and Ash et al. (2020).

Only one seed (the variance comes from retraining; see README). Needs torch + torchvision; a GPU
is strongly recommended.

    python scripts/train_cnn.py                                   # full run: 6 strategies, 50 -> 2000 labels
    python scripts/train_cnn.py --batch 100 --n-init 100 --rounds 19   # coarser: 100 -> 2000 (half the time)
    python scripts/train_cnn.py --smoke                            # ~1-2 min check on CPU, tiny budgets
    python scripts/train_cnn.py --full-label                       # also train once on all 50k (upper bound)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parents[1]          # active_learning/
ROOT = HERE.parent                                  # repo root
sys.path.insert(0, str(HERE / "al_demo"))

from strategies import STRATEGIES  # noqa: E402

MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


# --------------------------------------------------------------------------- data
def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_cifar10(data_dir, device, limit_test=None):
    """All of CIFAR-10 as normalized float tensors on `device` (~700 MB on GPU, fine for GB10)."""
    from torchvision import datasets
    tr = datasets.CIFAR10(data_dir, train=True, download=True)
    te = datasets.CIFAR10(data_dir, train=False, download=True)

    def to_tensor(ds, n=None):
        x = torch.from_numpy(ds.data[:n]).permute(0, 3, 1, 2).float().div_(255)
        x = (x - MEAN) / STD
        return x.to(device), np.asarray(ds.targets[:n], dtype=np.int64)

    X_tr, y_tr = to_tensor(tr)
    X_te, y_te = to_tensor(te, limit_test)
    return X_tr, y_tr, X_te, y_te


def augment(x):
    """Random crop (pad 4) + horizontal flip, done on the GPU for the whole batch."""
    n = x.shape[0]
    x = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dx = torch.randint(0, 9, (n,), device=x.device)
    dy = torch.randint(0, 9, (n,), device=x.device)
    ar = torch.arange(32, device=x.device)
    rows = (dy[:, None] + ar[None, :])[:, None, :, None].expand(n, 3, 32, 40)
    cols = (dx[:, None] + ar[None, :])[:, None, None, :].expand(n, 3, 32, 32)
    x = x.gather(2, rows).gather(3, cols)          # (n,3,40,40) -> (n,3,32,40) -> (n,3,32,32)
    flip = torch.rand(n, device=x.device) < 0.5
    x[flip] = x[flip].flip(3)
    return x


# --------------------------------------------------------------------------- model
def conv_bn(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                         nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class SmallCNN(nn.Module):
    """6 conv layers (VGG-style), ~0.3M params. embed() gives the penultimate 128-d vector."""

    def __init__(self, n_classes=10, width=32, emb_dim=128):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            conv_bn(3, w), conv_bn(w, w), nn.MaxPool2d(2),                 # 16x16
            conv_bn(w, 2 * w), conv_bn(2 * w, 2 * w), nn.MaxPool2d(2),     # 8x8
            conv_bn(2 * w, 4 * w), conv_bn(4 * w, emb_dim),                # 8x8
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(emb_dim, n_classes)

    def embed(self, x):
        return self.features(x)

    def forward(self, x):
        return self.fc(self.dropout(self.embed(x)))


def train_cnn(X, y, device, seed, epochs=40, min_steps=400, bs=64, lr=0.05, wd=5e-4,
              model_fn=None, amp=False):
    """Train a fresh SmallCNN from scratch on the labeled images (X already on device).

    Number of SGD steps = max(min_steps, epochs * n / bs): small labeled sets still get enough
    updates, large ones get `epochs` passes. Cosine learning-rate schedule.
    model_fn builds the network (default SmallCNN; train_resnet.py passes a ResNet-18).
    amp=True uses mixed precision on CUDA (bf16 if supported, else fp16) for speed.
    """
    torch.manual_seed(seed)
    model = (model_fn or SmallCNN)().to(device)
    use_amp = amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd, nesterov=True)
    n = len(X)
    bs = min(bs, n)
    steps = max(min_steps, math.ceil(epochs * n / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    y = torch.as_tensor(y, device=device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (bs,), generator=g).to(device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            loss = F.cross_entropy(model(augment(X[idx])), y[idx])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
    return model.eval()


@torch.inference_mode()
def embed_all(model, X, bs=2048):
    """Penultimate embeddings for every image (float32 numpy)."""
    return torch.cat([model.embed(X[i:i + bs]) for i in range(0, len(X), bs)]).float().cpu().numpy()


class LastLayer:
    """sklearn-style view of the CNN's final linear layer: predict_proba(E) = softmax(E W^T + b).

    Fed to the existing strategies together with the embeddings E, so they see exactly the CNN's
    probabilities; badge's gradient embedding (p - onehot) (x) [e, 1] is then the true
    last-layer gradient of the CNN.
    """

    def __init__(self, model):
        self.W = model.fc.weight.detach().float().cpu().numpy()
        self.b = model.fc.bias.detach().float().cpu().numpy()

    def predict_proba(self, E):
        z = E @ self.W.T + self.b
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)


# --------------------------------------------------------------------------- AL loop
def run_al_cnn(X_tr, y_tr, X_te, y_te, strategy, device, n_init=50, batch=50, rounds=39,
               seed=0, train_kw=None, log=print):
    """Same loop as al_demo/al_loop.run_al, but the model is a CNN retrained from scratch."""
    query = STRATEGIES[strategy]
    train_kw = train_kw or {}
    rng = np.random.default_rng(seed)
    is_labeled = np.zeros(len(y_tr), dtype=bool)
    # same seed -> same initial set as scripts/train.py, for every strategy
    is_labeled[np.random.default_rng(seed).choice(len(y_tr), n_init, replace=False)] = True

    rows, queried = [], []
    for r in range(rounds + 1):
        t0 = time.time()
        lab = np.flatnonzero(is_labeled)
        lab_t = torch.as_tensor(lab, device=device)
        # same network init / minibatch order for every strategy in round r
        model = train_cnn(X_tr[lab_t], y_tr[lab], device, seed=seed * 1000 + r, **train_kw)
        head = LastLayer(model)
        E_te = embed_all(model, X_te)
        acc = float((head.predict_proba(E_te).argmax(1) == y_te).mean())
        rows.append(dict(round=r, n_labels=len(lab), acc=acc, strategy=strategy, seed=seed,
                         seconds=round(time.time() - t0, 1)))
        log(f"[{strategy}] round {r:2d}  labels={len(lab):5d}  test acc={acc:.4f}  ({time.time() - t0:.1f}s)")
        if r == rounds:
            break
        E_tr = embed_all(model, X_tr)
        pool = np.flatnonzero(~is_labeled)
        pick = pool[query(head, E_tr[pool], batch, rng, X_labeled=E_tr[lab])]
        is_labeled[pick] = True
        queried.append(pick)
    return pd.DataFrame(rows), queried


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--strategies", nargs="+",
                    default=["random", "least_confidence", "entropy", "margin", "coreset", "badge"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-init", type=int, default=50)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=39)       # 50, 100, ..., 250, ..., 2000 labels
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--min-steps", type=int, default=400)
    ap.add_argument("--full-label", action="store_true", help="also train on all 50k labels once")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run for checking the code: 20 -> 60 labels, 30 steps, 1k test images")
    ap.add_argument("--out", default=str(HERE / "results" / "curves_cifar10_cnn.csv"))
    args = ap.parse_args()

    if args.smoke:
        args.n_init, args.batch, args.rounds, args.epochs, args.min_steps = 20, 20, 2, 1, 30
        args.out = str(Path(args.out).with_name("curves_cifar10_cnn_smoke.csv"))

    device = pick_device()
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    torch.backends.cudnn.benchmark = True
    X_tr, y_tr, X_te, y_te = load_cifar10(args.data_dir, device, limit_test=1000 if args.smoke else None)
    print(f"pool={tuple(X_tr.shape)}, test={tuple(X_te.shape)}")
    train_kw = dict(epochs=args.epochs, min_steps=args.min_steps)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    curves, queried = [], {}
    t_all = time.time()
    for s in args.strategies:
        t = time.time()
        df, q = run_al_cnn(X_tr, y_tr, X_te, y_te, s, device, n_init=args.n_init, batch=args.batch,
                           rounds=args.rounds, seed=args.seed, train_kw=train_kw)
        curves.append(df)
        queried[s] = np.stack(q) if q else np.zeros((0, args.batch), dtype=np.int64)
        pd.concat(curves, ignore_index=True).to_csv(out, index=False)    # save after each strategy
        print(f"{s:>16s}: final acc {df.acc.iloc[-1]:.4f} ({(time.time() - t) / 60:.1f} min)")
    np.savez_compressed(out.with_name(out.stem.replace("curves", "queried") + ".npz"), **queried)
    print(f"saved {out}  (total {(time.time() - t_all) / 60:.1f} min)")

    if args.full_label:
        t = time.time()
        steps = None if not args.smoke else 30
        model = train_cnn(X_tr, y_tr, device, seed=args.seed, epochs=args.epochs if not args.smoke else 1,
                          min_steps=steps or args.min_steps, bs=128, lr=0.1)
        acc = float((LastLayer(model).predict_proba(embed_all(model, X_te)).argmax(1) == y_te).mean())
        path = out.with_name(out.stem.replace("curves", "full_label_acc") + ".json")
        path.write_text(json.dumps({"acc": acc}))
        print(f"full-label CNN: test acc {acc:.4f} ({(time.time() - t) / 60:.1f} min) -> {path}")


if __name__ == "__main__":
    main()
