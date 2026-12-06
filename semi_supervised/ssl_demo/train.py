"""One training loop for the three methods compared in Demo 1.

    supervised    : only the 250 labeled images                          L = Ls
    pseudo_label  : Lee (2013). Hard label = argmax of the model's own prediction on a (weakly
                    augmented) unlabeled image; the loss is applied to the *same* view.
                    Only confident predictions (max prob >= tau) are kept, as in Eq. (2) of the
                    FixMatch paper, and the weight alpha(t) ramps up linearly (Lee's Eq. 16).
                                                                          L = Ls + alpha(t) * Lu
    fixmatch      : Sohn et al. (2020). Hard label from the *weak* view, loss on the *strong* view.
                                                                          L = Ls + lambda_u * Lu
    Lu = 1/(mu*B) * sum_b 1[max q_b >= tau] * CE(argmax q_b, p(y | view_b))

Shared settings follow FixMatch Table 2 / Sec. 4: WRN-28-2, SGD + Nesterov (momentum 0.9),
lr 0.03 with cosine decay lr*cos(7*pi*k / 16K), weight decay 5e-4, B = 64, mu = 7, tau = 0.95,
evaluation with an EMA (0.999) of the weights.
"""
import copy
import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import data as D
from .wrn import wrn28_2

METHODS = ("supervised", "pseudo_label", "fixmatch")


@dataclass
class Config:
    method: str = "fixmatch"
    num_labels: int = 250
    seed: int = 0
    iters: int = 2 ** 16          # paper: 2**20
    batch_size: int = 64          # B (labeled batch)
    mu: int = 7                   # unlabeled batch = mu * B
    lr: float = 0.03
    momentum: float = 0.9
    weight_decay: float = 5e-4
    ema: float = 0.999
    tau: float = 0.95             # confidence threshold
    lambda_u: float = 1.0         # FixMatch unlabeled weight; also final alpha for pseudo-label
    pl_warmup: float = 0.4        # pseudo-label: alpha(t) ramps 0 -> lambda_u over this fraction
    eval_every: int = 1024
    log_every: int = 128
    workers: int = 8
    amp: bool = True              # bf16 autocast on CUDA
    synthetic: bool = False       # random data, only to check that the code runs
    out_dir: str = ""

    def run_name(self):
        return f"{self.method}_{self.num_labels}_seed{self.seed}"


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def infinite(loader):
    while True:
        yield from loader


def cosine_lr(cfg, step):
    return cfg.lr * math.cos(7 * math.pi * step / (16 * cfg.iters))


def unsup_weight(cfg, step):
    if cfg.method == "pseudo_label":
        return cfg.lambda_u * min(1.0, step / max(1, cfg.pl_warmup * cfg.iters))
    return cfg.lambda_u


def make_optimizer(cfg, model):
    no_decay = ["bias", "bn"]
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
         "weight_decay": 0.0},
    ]
    return torch.optim.SGD(groups, lr=cfg.lr, momentum=cfg.momentum, nesterov=True)


@torch.no_grad()
def ema_update(ema_model, model, decay):
    for pe, p in zip(ema_model.parameters(), model.parameters()):
        pe.mul_(decay).add_(p.detach(), alpha=1 - decay)
    for be, b in zip(ema_model.buffers(), model.buffers()):
        be.copy_(b)


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    probs = []
    for x, _ in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            probs.append(model(x.to(device, non_blocking=True)).float().softmax(1).cpu())
    model.train()
    return torch.cat(probs)


def train(cfg: Config):
    assert cfg.method in METHODS, cfg.method
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = pick_device()
    amp = cfg.amp and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    out = Path(cfg.out_dir) / cfg.run_name()
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    print(f"[{cfg.run_name()}] device={device} amp={amp} -> {out}", flush=True)

    # ---------------- data ----------------
    x_tr, y_tr, x_te, y_te = D.load_cifar10(synthetic=cfg.synthetic)
    lab_idx = D.make_labeled_split(y_tr, cfg.num_labels, seed=cfg.seed)
    pin = device.type == "cuda"
    kw = dict(num_workers=cfg.workers, pin_memory=pin, drop_last=True,
              persistent_workers=cfg.workers > 0)
    lab_loader = DataLoader(D.LabeledDataset(x_tr[lab_idx], y_tr[lab_idx]),
                            batch_size=cfg.batch_size, shuffle=True, **kw)
    lab_iter = infinite(lab_loader)
    use_unlabeled = cfg.method != "supervised"
    if use_unlabeled:
        ulb_loader = DataLoader(D.UnlabeledDataset(x_tr, y_tr), batch_size=cfg.mu * cfg.batch_size,
                                shuffle=True, **kw)
        ulb_iter = infinite(ulb_loader)
    ev = dict(batch_size=512, shuffle=False, num_workers=min(cfg.workers, 4), pin_memory=pin)
    test_loader = DataLoader(D.TestDataset(x_te, y_te), **ev)
    # whole training set without augmentation: how good would the pseudo-labels be right now?
    train_eval_loader = DataLoader(D.TestDataset(x_tr, y_tr), **ev)

    # ---------------- model ----------------
    model = wrn28_2().to(device).to(memory_format=torch.channels_last)
    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    opt = make_optimizer(cfg, model)

    start = 0
    ckpt_path = out / "last.pt"
    if ckpt_path.exists():                               # resume an interrupted run
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        ema_model.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
        print(f"resumed from step {start}", flush=True)

    log_f = open(out / "train_log.csv", "a", newline="")
    log_w = csv.writer(log_f)
    eval_f = open(out / "eval_log.csv", "a", newline="")
    eval_w = csv.writer(eval_f)
    if start == 0:
        log_w.writerow(["step", "lr", "w_u", "loss_x", "loss_u", "mask_rate", "pl_acc_masked",
                        "sec_per_step"])
        eval_w.writerow(["step", "test_acc_ema", "test_acc_raw", "unl_acc", "unl_conf_rate",
                         "unl_conf_acc"])

    model.train()
    ema_model.train()
    agg = dict(loss_x=0.0, loss_u=0.0, mask=0.0, pl_correct=0.0, n=0)
    t0 = time.time()
    for step in range(start, cfg.iters):
        lr = cosine_lr(cfg, step)
        for g in opt.param_groups:
            g["lr"] = lr
        w_u = unsup_weight(cfg, step)

        x_l, y_l = next(lab_iter)
        x_l, y_l = x_l.to(device, non_blocking=True), y_l.to(device, non_blocking=True)
        B = x_l.size(0)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            if not use_unlabeled:
                logits_l = model(x_l.contiguous(memory_format=torch.channels_last)).float()
                loss_x = F.cross_entropy(logits_l, y_l)
                loss_u = torch.zeros((), device=device)
                mask = pl_ok = torch.zeros(1, device=device)
            else:
                u_w, u_s, u_y, _ = next(ulb_iter)
                u_w, u_y = u_w.to(device, non_blocking=True), u_y.to(device, non_blocking=True)
                if cfg.method == "fixmatch":
                    u_s = u_s.to(device, non_blocking=True)
                    inp = torch.cat([x_l, u_w, u_s])
                else:                                         # pseudo-label: weak view only
                    inp = torch.cat([x_l, u_w])
                logits = model(inp.contiguous(memory_format=torch.channels_last)).float()
                logits_l = logits[:B]
                loss_x = F.cross_entropy(logits_l, y_l)
                if cfg.method == "fixmatch":
                    logits_w, logits_s = logits[B:].chunk(2)
                    student = logits_s                         # predict on the strong view
                else:
                    logits_w = logits[B:]
                    student = logits_w                         # predict on the same weak view
                probs = logits_w.detach().softmax(1)
                conf, pseudo = probs.max(1)
                mask = (conf >= cfg.tau).float()
                loss_u = (F.cross_entropy(student, pseudo, reduction="none") * mask).mean()
                pl_ok = (pseudo == u_y).float() * mask
            loss = loss_x + w_u * loss_u

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        ema_update(ema_model, model, cfg.ema)

        agg["loss_x"] += loss_x.item()
        agg["loss_u"] += loss_u.item()
        agg["mask"] += mask.mean().item()
        agg["pl_correct"] += pl_ok.sum().item() / max(1.0, mask.sum().item())
        agg["n"] += 1
        s = step + 1
        if s % cfg.log_every == 0 or s == cfg.iters:
            n = agg["n"]
            sps = (time.time() - t0) / n
            log_w.writerow([s, f"{lr:.5f}", f"{w_u:.3f}", f"{agg['loss_x'] / n:.4f}",
                            f"{agg['loss_u'] / n:.4f}", f"{agg['mask'] / n:.4f}",
                            f"{agg['pl_correct'] / n:.4f}", f"{sps:.4f}"])
            log_f.flush()
            eta = (cfg.iters - s) * sps / 60
            print(f"step {s:>7}/{cfg.iters} lr {lr:.4f} Lx {agg['loss_x'] / n:.3f} "
                  f"Lu {agg['loss_u'] / n:.3f} mask {agg['mask'] / n:.2f} "
                  f"{sps * 1000:.0f} ms/step  ETA {eta:.0f} min", flush=True)
            agg = dict(loss_x=0.0, loss_u=0.0, mask=0.0, pl_correct=0.0, n=0)
            t0 = time.time()

        if s % cfg.eval_every == 0 or s == cfg.iters:
            p_test_ema = predict(ema_model, test_loader, device, amp)
            p_test_raw = predict(model, test_loader, device, amp)
            p_unl = predict(model, train_eval_loader, device, amp)    # the pseudo-label generator
            yt, yu = torch.as_tensor(y_te), torch.as_tensor(y_tr)
            acc_ema = (p_test_ema.argmax(1) == yt).float().mean().item()
            acc_raw = (p_test_raw.argmax(1) == yt).float().mean().item()
            c, pu = p_unl.max(1)
            conf = c >= cfg.tau
            unl_acc = (pu == yu).float().mean().item()
            conf_rate = conf.float().mean().item()
            conf_acc = (pu[conf] == yu[conf]).float().mean().item() if conf.any() else float("nan")
            eval_w.writerow([s, f"{acc_ema:.4f}", f"{acc_raw:.4f}", f"{unl_acc:.4f}",
                             f"{conf_rate:.4f}", f"{conf_acc:.4f}"])
            eval_f.flush()
            print(f"  [eval] step {s}: test acc (EMA) {acc_ema:.2%}  raw {acc_raw:.2%} | "
                  f"unlabeled: acc {unl_acc:.2%}, confident {conf_rate:.2%} "
                  f"(acc {conf_acc:.2%})", flush=True)
            torch.save({"model": model.state_dict(), "ema": ema_model.state_dict(),
                        "opt": opt.state_dict(), "step": s}, ckpt_path)

    # ---------------- final artifacts (small, committed to git) ----------------
    p_test = predict(ema_model, test_loader, device, amp)
    p_train = predict(ema_model, train_eval_loader, device, amp)
    np.savez_compressed(out / "predictions.npz",
                        test_probs=p_test.numpy().astype(np.float16), test_labels=y_te,
                        train_probs=p_train.numpy().astype(np.float16), train_labels=y_tr,
                        labeled_idx=lab_idx)
    final_acc = (p_test.argmax(1) == torch.as_tensor(y_te)).float().mean().item()
    (out / "final.json").write_text(json.dumps({"run": cfg.run_name(), "iters": cfg.iters,
                                                "test_acc_ema": final_acc}, indent=2))
    torch.save(ema_model.state_dict(), out / "model_ema.pt")
    log_f.close()
    eval_f.close()
    print(f"[{cfg.run_name()}] done. final test accuracy (EMA) = {final_acc:.2%}", flush=True)
    return final_acc
