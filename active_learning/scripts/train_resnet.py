"""Active learning on CIFAR-10 images with a ResNet-18 retrained FROM SCRATCH every round.

Each round a fresh network is trained on the labeled images only, then used to score the pool:
  * model: ResNet-18 (CIFAR variant: 3x3 stem, no max-pool), no pre-training, 512-d embedding
  * strategies: random, least_confidence, entropy, badge (reused unchanged from al_demo/strategies/)
  * budget: 500 random labels, then +500 per round up to 5000 (10 points)
  * 5 seeds (0-4); each seed has its own initial 500, shared by all 3 strategies
The strategies receive the network's penultimate embeddings E plus its last linear layer
(LastLayer below: predict_proba(E) = softmax(E W^T + b), exactly the network's own output), so
least confidence / entropy use the ResNet's softmax and BADGE its true last-layer gradient
embedding (Ash et al., 2020, who also retrain ResNet-18 from scratch every round).

Needs torch + torchvision + pandas and a CUDA GPU (mixed precision is used automatically).

    python scripts/train_resnet.py --data-dir ..\\..\\1126lab\\data            # full run
    python scripts/train_resnet.py --data-dir ..\\..\\1126lab\\data --resume   # continue after a stop
    python scripts/train_resnet.py --smoke                                      # quick code check

  ImageNet-pretrained variant (fine-tune from IMAGENET1K_V1 every round; 50 -> 2000 labels step 50,
  6 strategies, seed 0 by default; output results/curves_cifar10_resnet18_pretrained.csv):
    python scripts/train_resnet.py --pretrained --data-dir ..\\..\\1126lab\\data
    python scripts/train_resnet.py --pretrained --seeds 0 1 2 --resume --data-dir ..\\..\\1126lab\\data

  Upper bound for the same model (train once on all 50k labels; --resume skips finished AL runs):
    python scripts/train_resnet.py --pretrained --seeds 0 1 2 --resume --full-label --data-dir ..\\..\\1126lab\\data
    -> results/full_label_acc_cifar10_resnet18_pretrained.json

Results are saved after every (strategy, seed) run to results/curves_cifar10_resnet18.csv,
so an interrupted run can be continued with --resume.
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
from torchvision import models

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
    """All of CIFAR-10 as normalized float tensors on `device` (~700 MB on GPU)."""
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


# --------------------------------------------------------------------------- training
def train_net(X, y, device, seed, model_fn, epochs=40, min_steps=400, bs=64, lr=0.05, wd=5e-4,
              amp=False):
    """Train a fresh network (built by model_fn) on the labeled images (X already on device).

    Number of SGD steps = max(min_steps, epochs * n / bs): small labeled sets still get enough
    updates, large ones get `epochs` passes. One-cycle learning-rate schedule.
    amp=True uses mixed precision on CUDA (bf16 if supported, else fp16) for speed.
    """
    torch.manual_seed(seed)
    model = model_fn().to(device)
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


class LastLayer:
    """sklearn-style view of the network's final linear layer: predict_proba(E) = softmax(E W^T + b).

    Fed to the existing strategies together with the embeddings E, so they see exactly the
    network's probabilities; badge's gradient embedding (p - onehot) (x) [e, 1] is then the true
    last-layer gradient.
    """

    def __init__(self, model):
        self.W = model.fc.weight.detach().float().cpu().numpy()
        self.b = model.fc.bias.detach().float().cpu().numpy()

    def predict_proba(self, E):
        z = E @ self.W.T + self.b
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)


# --------------------------------------------------------------------------- models


class ResNet18(nn.Module):
    """torchvision ResNet-18 adapted to 32x32 images, trained from scratch (weights=None)."""

    def __init__(self, n_classes=10):
        super().__init__()
        net = models.resnet18(weights=None, num_classes=n_classes)
        net.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)   # 32x32 stays 32x32
        net.maxpool = nn.Identity()
        self.fc = net.fc
        net.fc = nn.Identity()          # net(x) now returns the 512-d penultimate embedding
        self.body = net

    def embed(self, x):
        return self.body(x)

    def forward(self, x):
        return self.fc(self.embed(x))


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class ResNet18Pretrained(nn.Module):
    """ImageNet-pretrained ResNet-18 (IMAGENET1K_V1), fine-tuned end to end.

    The original architecture is kept unchanged (7x7 stride-2 stem + max-pool), so every pretrained
    weight is used. The 32x32 CIFAR images (already augmented, CIFAR-normalized) are re-normalized
    with ImageNet statistics and upsampled to `size` x `size` on the GPU. With size=128 the compute per
    image is about the same as the from-scratch CIFAR ResNet-18 above.
    Only the final layer is new (10 classes). A fresh copy of the pretrained weights is loaded every
    round, so rounds never continue from the previous round's weights.
    """

    def __init__(self, n_classes=10, size=128):
        super().__init__()
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.fc = nn.Linear(net.fc.in_features, n_classes)
        net.fc = nn.Identity()
        self.body = net
        self.size = size
        # x_cifar_norm -> pixel in [0,1] -> ImageNet-normalized:  x * scale + shift
        scale = STD / IMAGENET_STD
        shift = (MEAN - IMAGENET_MEAN) / IMAGENET_STD
        self.register_buffer("scale", scale)
        self.register_buffer("shift", shift)

    def embed(self, x):
        x = x * self.scale + self.shift
        x = nn.functional.interpolate(x, size=self.size, mode="bilinear", align_corners=False)
        return self.body(x)

    def forward(self, x):
        return self.fc(self.embed(x))


@torch.inference_mode()
def embed_all(model, X, bs=1000):
    """Penultimate embeddings (float32 numpy), with mixed precision on CUDA."""
    with torch.autocast(X.device.type, dtype=torch.bfloat16, enabled=X.device.type == "cuda"):
        return torch.cat([model.embed(X[i:i + bs]).float() for i in range(0, len(X), bs)]).cpu().numpy()


def run_one(X_tr, y_tr, X_te, y_te, strategy, seed, device, n_init, batch, rounds, train_kw,
            model_fn=ResNet18):
    query = STRATEGIES[strategy]
    rng = np.random.default_rng(seed)
    is_labeled = np.zeros(len(y_tr), dtype=bool)
    is_labeled[np.random.default_rng(seed).choice(len(y_tr), n_init, replace=False)] = True

    rows, queried = [], []
    for r in range(rounds + 1):
        t0 = time.time()
        lab = np.flatnonzero(is_labeled)
        model = train_net(X_tr[torch.as_tensor(lab, device=device)], y_tr[lab], device,
                          seed=seed * 1000 + r, model_fn=model_fn, **train_kw)
        head = LastLayer(model)
        acc = float((head.predict_proba(embed_all(model, X_te)).argmax(1) == y_te).mean())
        rows.append(dict(round=r, n_labels=len(lab), acc=acc, strategy=strategy, seed=seed,
                         seconds=round(time.time() - t0, 1)))
        print(f"[{strategy} seed {seed}] round {r:2d}  labels={len(lab):5d}  test acc={acc:.4f}"
              f"  ({time.time() - t0:.0f}s)", flush=True)
        if r == rounds:
            break
        E_tr = embed_all(model, X_tr)
        pool = np.flatnonzero(~is_labeled)
        pick = pool[query(head, E_tr[pool], batch, rng, X_labeled=E_tr[lab])]
        is_labeled[pick] = True
        queried.append(pick)
        del model
    return pd.DataFrame(rows), queried


ALL6 = ["random", "least_confidence", "entropy", "margin", "coreset", "badge"]
PRESETS = {
    # ResNet-18 from scratch: 500 -> 5000 labels, 4 strategies, 5 seeds
    "scratch": dict(strategies=["random", "least_confidence", "entropy", "badge"], seeds=[0, 1, 2, 3, 4],
                    n_init=500, batch=500, rounds=9, epochs=50, min_steps=500, bs=128, lr=0.1,
                    out=str(HERE / "results" / "curves_cifar10_resnet18.csv")),
    # ImageNet-pretrained ResNet-18, fine-tuned: 50 -> 2000 labels (same budgets as train.py),
    # 6 strategies, seed 0 (add more with --seeds 0 1 2). Lower learning rate for fine-tuning.
    "pretrained": dict(strategies=ALL6, seeds=[0], n_init=50, batch=50, rounds=39,
                       epochs=30, min_steps=200, bs=64, lr=0.01,
                       out=str(HERE / "results" / "curves_cifar10_resnet18_pretrained.csv")),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--pretrained", action="store_true",
                    help="fine-tune ImageNet-pretrained ResNet-18 instead of training from scratch")
    # defaults depend on the mode; see PRESETS below
    ap.add_argument("--strategies", nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--n-init", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--min-steps", type=int)
    ap.add_argument("--bs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--size", type=int, default=128, help="(--pretrained) input size after upsampling")
    ap.add_argument("--resume", action="store_true", help="skip (strategy, seed) runs already in --out")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run for checking the code: 1 seed, 20 -> 60 labels, 20 steps, 1k test images")
    ap.add_argument("--full-label", action="store_true",
                    help="after the AL runs, also train once on all 50k labels (upper bound); "
                         "use with --resume to skip AL runs that are already done")
    ap.add_argument("--full-label-epochs", type=int,
                    help="epochs for --full-label (default: 10 with --pretrained, else --epochs)")
    ap.add_argument("--out")
    args = ap.parse_args()

    preset = PRESETS["pretrained" if args.pretrained else "scratch"]
    for k, v in preset.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    print("settings:", {k: getattr(args, k) for k in preset})

    if args.smoke:
        args.seeds, args.n_init, args.batch, args.rounds = [0], 20, 20, 2
        args.epochs, args.min_steps, args.bs = 1, 20, 16
        args.out = str(Path(args.out).with_name(Path(args.out).stem + "_smoke.csv"))

    device = pick_device()
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    torch.backends.cudnn.benchmark = True
    X_tr, y_tr, X_te, y_te = load_cifar10(args.data_dir, device, limit_test=1000 if args.smoke else None)
    print(f"pool={tuple(X_tr.shape)}, test={tuple(X_te.shape)}")
    train_kw = dict(epochs=args.epochs, min_steps=args.min_steps, bs=args.bs, lr=args.lr, amp=True)
    model_fn = (lambda: ResNet18Pretrained(size=args.size)) if args.pretrained else ResNet18

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    q_path = out.with_name(out.stem.replace("curves", "queried") + ".npz")
    curves = [pd.read_csv(out)] if args.resume and out.exists() else []
    queried = dict(np.load(q_path)) if args.resume and q_path.exists() else {}
    done = set(map(tuple, curves[0][["strategy", "seed"]].drop_duplicates().values)) if curves else set()

    t_all = time.time()
    for seed in args.seeds:
        for s in args.strategies:
            if (s, seed) in done:
                print(f"skip {s} seed {seed} (already in {out.name})")
                continue
            t = time.time()
            df, q = run_one(X_tr, y_tr, X_te, y_te, s, seed, device,
                            args.n_init, args.batch, args.rounds, train_kw, model_fn=model_fn)
            curves.append(df)
            queried[f"{s}_seed{seed}"] = np.stack(q) if q else np.zeros((0, args.batch), dtype=np.int64)
            pd.concat(curves, ignore_index=True).to_csv(out, index=False)
            np.savez_compressed(q_path, **queried)
            print(f"== {s} seed {seed}: final acc {df.acc.iloc[-1]:.4f} "
                  f"({(time.time() - t) / 60:.1f} min, total {(time.time() - t_all) / 60:.1f} min)", flush=True)
    print(f"saved {out}")

    if args.full_label:
        # Upper bound for this exact model: train once on all 50k labels, same recipe as the AL rounds
        # (pretrained: fine-tune from ImageNet weights; scratch: from random init).
        ep = args.full_label_epochs or (10 if args.pretrained else args.epochs)
        fl_kw = dict(train_kw, epochs=ep, bs=max(args.bs, 128))
        if args.smoke:
            fl_kw.update(epochs=1, min_steps=20)
        t = time.time()
        model = train_net(X_tr, y_tr, device, seed=0, model_fn=model_fn, **fl_kw)
        acc = float((LastLayer(model).predict_proba(embed_all(model, X_te)).argmax(1) == y_te).mean())
        path = out.with_name(out.stem.replace("curves", "full_label_acc") + ".json")
        path.write_text(json.dumps({"acc": acc, "epochs": fl_kw["epochs"], "bs": fl_kw["bs"], "lr": fl_kw["lr"]}))
        print(f"full-label ({len(y_tr):,} labels, {fl_kw['epochs']} epochs): test acc {acc:.4f} "
              f"({(time.time() - t) / 60:.1f} min) -> {path}", flush=True)


if __name__ == "__main__":
    main()
