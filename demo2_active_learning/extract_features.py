"""Extract frozen ImageNet ResNet-18 features for CIFAR-10 (run once).

Needs torch + torchvision. Uses CUDA if available (ds04: ~1-2 min), else Apple MPS, else CPU
(CPU: roughly 10-30 min). Output: data/cifar10_resnet18.npz with float16 arrays
X_train (50000, 512), y_train, X_test (10000, 512), y_test.

    python demo2_active_learning/extract_features.py
    python demo2_active_learning/extract_features.py --limit 512   # quick check on a few images
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

ROOT = Path(__file__).resolve().parents[1]   # repo root


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.inference_mode()
def extract(model, ds, device, batch_size, workers):
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=device.type == "cuda")
    feats, labels = [], []
    for i, (x, y) in enumerate(loader):
        feats.append(model(x.to(device, non_blocking=True)).float().cpu().numpy())
        labels.append(y.numpy())
        if i % 20 == 0:
            print(f"  batch {i + 1}/{len(loader)}", flush=True)
    return np.concatenate(feats).astype(np.float16), np.concatenate(labels).astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "data" / "cifar10_resnet18.npz"))
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="only use the first N images per split")
    args = ap.parse_args()

    device = pick_device()
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Identity()           # keep the 512-d penultimate features
    model = model.eval().to(device)

    tf = transforms.Compose([
        transforms.Resize(224),               # CIFAR is 32x32; ResNet was trained on 224x224
        transforms.ToTensor(),
        transforms.Normalize(weights.transforms().mean, weights.transforms().std),
    ])
    splits = {}
    for split, train in [("train", True), ("test", False)]:
        ds = datasets.CIFAR10(args.data_dir, train=train, download=True, transform=tf)
        if args.limit:
            ds = Subset(ds, range(min(args.limit, len(ds))))
        t = time.time()
        print(f"extracting {split} ({len(ds)} images)")
        splits[split] = extract(model, ds, device, args.batch_size, args.workers)
        print(f"  done in {time.time() - t:.1f}s")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X_train=splits["train"][0], y_train=splits["train"][1],
                        X_test=splits["test"][0], y_test=splits["test"][1])
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
