"""Stage 5 (PLAN 5070Ti): Class-Incremental CIFAR-100 (Paper Tables 3 & 4).

20 tasks (+5 classes/task), 200 epochs/task, SGD (lr=0.1->0.02->0.004->0.0008, m=0.9, wd=5e-4, batch=100).
All images are kept on GPU with batched GPU random crop + horizontal flip for high throughput on 5070 Ti.
"""
import argparse, copy, json, os, subprocess, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

ROOT = Path(__file__).resolve().parents[1]
CIFAR_ROOT = Path("/mnt/d/experiments/cl-replay-toy/data/cifar100")

class BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))

class CifarResNet18(nn.Module):
    def __init__(self, width_scale=1.0, num_classes=100):
        super().__init__()
        c = [max(1, int(round(ch * width_scale))) for ch in (64, 128, 256, 512)]
        self.conv1 = nn.Conv2d(3, c[0], 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c[0])
        self.layer1 = self._make_layer(c[0], c[0], 2, stride=1)
        self.layer2 = self._make_layer(c[0], c[1], 2, stride=2)
        self.layer3 = self._make_layer(c[1], c[2], 2, stride=2)
        self.layer4 = self._make_layer(c[2], c[3], 2, stride=2)
        self.fc = nn.Linear(c[3], num_classes)

    def _make_layer(self, in_c, out_c, n_blocks, stride):
        layers = [BasicBlock(in_c, out_c, stride)]
        for _ in range(1, n_blocks):
            layers.append(BasicBlock(out_c, out_c, 1))
        return nn.Sequential(*layers)

    def features(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        return F.adaptive_avg_pool2d(out, 1).flatten(1)

    def forward(self, x):
        return self.fc(self.features(x))

def load_cifar100_gpu(device):
    mean = torch.tensor([0.5071, 0.4867, 0.4408], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.2675, 0.2565, 0.2761], device=device).view(1, 3, 1, 1)
    tr = torchvision.datasets.CIFAR100(root=str(CIFAR_ROOT), train=True, download=False)
    te = torchvision.datasets.CIFAR100(root=str(CIFAR_ROOT), train=False, download=False)
    x_tr = torch.from_numpy(tr.data).permute(0, 3, 1, 2).float().to(device) / 255.0
    x_tr = (x_tr - mean) / std
    y_tr = torch.tensor(tr.targets, dtype=torch.long, device=device)
    x_te = torch.from_numpy(te.data).permute(0, 3, 1, 2).float().to(device) / 255.0
    x_te = (x_te - mean) / std
    y_te = torch.tensor(te.targets, dtype=torch.long, device=device)
    return x_tr, y_tr, x_te, y_te

def augment_gpu(x):
    # Batched random horizontal flip + random crop (pad=4 reflect) on GPU
    B, C, H, W = x.shape
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip.view(B, 1, 1, 1), x.flip(-1), x)
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dy = torch.randint(0, 9, (B,), device=x.device)
    dx = torch.randint(0, 9, (B,), device=x.device)
    # Vectorized crop via grid/index
    rows = dy[:, None] + torch.arange(H, device=x.device)[None, :]
    cols = dx[:, None] + torch.arange(W, device=x.device)[None, :]
    b_idx = torch.arange(B, device=x.device)[:, None, None, None]
    c_idx = torch.arange(C, device=x.device)[None, :, None, None]
    return xp[b_idx, c_idx, rows[:, None, :, None], cols[:, None, None, :]]

def make_soft_labels(y, n_classes, soft_m):
    t = torch.full((len(y), n_classes), soft_m / (n_classes - 1), device=y.device)
    t.scatter_(1, y[:, None], 1.0 - soft_m)
    return t

def gmixup_batch(x, y, n_classes, soft_m=0.1, alpha=1.0):
    B = len(x)
    perm = torch.randperm(B, device=x.device)
    x2, y2 = x[perm], y[perm]
    m = torch.distributions.Beta(alpha, alpha).sample((B,)).to(x.device)
    xm = m.view(B, 1, 1, 1) * x + (1.0 - m.view(B, 1, 1, 1)) * x2
    t1 = make_soft_labels(y, n_classes, soft_m)
    t2 = make_soft_labels(y2, n_classes, soft_m)
    # Inter-class: standard convex mixup
    ym = m[:, None] * t1 + (1.0 - m[:, None]) * t2
    # Intra-class: confidence amplification per Eq. (15) / Alg. 1
    same = (y == y2)
    if same.any():
        ms = m[same]
        ys = y[same]
        yk = (1.0 - soft_m) + (soft_m / 2.0) - soft_m * (0.5 - ms).abs()
        y_other = (1.0 - yk) / (n_classes - 1)
        ym_same = y_other[:, None].expand(-1, n_classes).clone()
        ym_same.scatter_(1, ys[:, None], yk[:, None])
        ym[same] = ym_same
    return xm, ym

def ftle_power_iter(model, x, n_iter=20):
    """Estimate max singular value of d(features)/dx via power iteration (batch)."""
    model.eval()
    x_in = x.detach().requires_grad_(True)
    v = torch.randn_like(x_in)
    v = v / (v.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-12)
    with torch.enable_grad():
        h = model.features(x_in)
        for _ in range(n_iter):
            # J v via forward-mode or double backward: use R-op (u = Jv via autograd trick)
            u = torch.randn_like(h).requires_grad_(True)
            vjp = torch.autograd.grad(h, x_in, grad_outputs=u, create_graph=True, retain_graph=True)[0]
            jv = torch.autograd.grad(vjp, u, grad_outputs=v, retain_graph=True)[0].detach()
            jv_norm = jv.norm(dim=1, keepdim=True) + 1e-12
            u_unit = jv / jv_norm
            jt_u = torch.autograd.grad(h, x_in, grad_outputs=u_unit, retain_graph=True)[0].detach()
            v = jt_u / (jt_u.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-12)
        # Final Rayleigh quotient
        u = torch.randn_like(h).requires_grad_(True)
        vjp = torch.autograd.grad(h, x_in, grad_outputs=u, create_graph=True, retain_graph=True)[0]
        jv = torch.autograd.grad(vjp, u, grad_outputs=v, retain_graph=False)[0].detach()
        sigma = jv.norm(dim=1)
    return torch.log(sigma.clamp_min(1e-30)).cpu().numpy()

@torch.no_grad()
def eval_metrics(model, x_te, y_te, n_classes, ftle_n=128):
    model.eval()
    logits = []
    feats = []
    for i in range(0, len(x_te), 256):
        h = model.features(x_te[i:i+256])
        feats.append(h)
        logits.append(model.fc(h)[:, :n_classes])
    logits = torch.cat(logits)
    feats = torch.cat(feats)
    acc = (logits.argmax(1) == y_te).float().mean().item()
    dead_frac = (feats <= 0).all(dim=0).float().mean().item()
    # Effective rank (Roy & Vetterli 2007)
    fc = feats - feats.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(fc.float())
    p = s / (s.sum() + 1e-12)
    p = p[p > 1e-12]
    eff_rank = float(torch.exp(-(p * torch.log(p)).sum()).item())
    wnorm = float(sum((param.detach() ** 2).sum().item() for param in model.parameters()) ** 0.5)
    # FTLE on subset
    sub_x = x_te[:min(ftle_n, len(x_te))]
    ftle = ftle_power_iter(model, sub_x, n_iter=15)
    return {
        "test_acc": acc, "dead_frac": dead_frac, "eff_rank": eff_rank, "weight_norm": wnorm,
        "ftleA_mean": float(np.mean(ftle)), "ftleA_std": float(np.std(ftle)),
    }

def set_lr(opt, epoch, base_lr=0.1):
    if epoch == 0: lr = base_lr
    elif epoch == 60: lr = round(base_lr * 0.2, 5)
    elif epoch == 120: lr = round(base_lr * 0.04, 5)
    elif epoch == 160: lr = round(base_lr * 0.008, 5)
    else: return
    for g in opt.param_groups:
        g["lr"] = lr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["nointv", "reinit", "l2init", "gmixup", "reinit_gmixup"], required=True)
    ap.add_argument("--width-scale", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--soft-m", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--l2init-lambda", type=float, default=1e-3)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()

    device = "cuda"
    run_dir = ROOT / "runs" / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "pid").write_text(f"{os.getpid()}\n")

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    x_tr_all, y_tr_all, x_te_all, y_te_all = load_cifar100_gpu(device)
    # Deterministic class permutation per seed
    class_order = torch.randperm(100, generator=torch.Generator().manual_seed(1000 + a.seed)).to(device)
    inv_order = torch.empty_like(class_order)
    inv_order[class_order] = torch.arange(100, device=device)
    y_tr_all = inv_order[y_tr_all]
    y_te_all = inv_order[y_te_all]

    cfg = {**vars(a), "batch": 100, "lr": 0.1, "momentum": 0.9, "weight_decay": 5e-4,
           "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()}
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    model = CifarResNet18(width_scale=a.width_scale, num_classes=100).to(device)
    init_params = {k: v.detach().clone() for k, v in model.named_parameters()}
    rows, start_t, elapsed = [], 1, 0.0
    ckpt_path = run_dir / "ckpt.pt"
    if ckpt_path.exists():
        st = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        init_params = st["init_params"]
        rows, start_t, elapsed = st["rows"], st["next_t"], st["elapsed"]

    t0 = time.time()
    for t in range(start_t, a.tasks + 1):
        n_cls = 5 * t
        tr_mask = y_tr_all < n_cls
        te_mask = y_te_all < n_cls
        x_tr, y_tr = x_tr_all[tr_mask], y_tr_all[tr_mask]
        x_te, y_te = x_te_all[te_mask], y_te_all[te_mask]

        if a.method in ("reinit", "reinit_gmixup"):
            torch.manual_seed(a.seed * 1000 + t)
            model = CifarResNet18(width_scale=a.width_scale, num_classes=100).to(device)

        opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        use_gmixup = a.method in ("gmixup", "reinit_gmixup")
        for ep in range(a.epochs):
            set_lr(opt, ep, 0.1)
            model.train()
            perm = torch.randperm(len(x_tr), device=device)
            for idx in perm.split(100):
                xb = augment_gpu(x_tr[idx])
                yb = y_tr[idx]
                if use_gmixup:
                    xb, tb = gmixup_batch(xb, yb, n_cls, soft_m=a.soft_m, alpha=a.alpha)
                else:
                    tb = make_soft_labels(yb, n_cls, a.soft_m)
                logits = model(xb)[:, :n_cls]
                loss = -(tb * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
                if a.method == "l2init":
                    reg = sum(((p - init_params[n]) ** 2).sum() for n, p in model.named_parameters())
                    loss = loss + 0.5 * a.l2init_lambda * reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        # Evaluate
        m = eval_metrics(model, x_te, y_te, n_cls)
        # Train acc on subset of 2000 samples
        with torch.no_grad():
            model.eval()
            tr_sub = torch.randperm(len(x_tr), device=device)[:min(2000, len(x_tr))]
            tr_acc = (model(x_tr[tr_sub])[:, :n_cls].argmax(1) == y_tr[tr_sub]).float().mean().item()
        row = {"task": t, "n_classes": n_cls, "train_acc": tr_acc, **m, "wall_time": elapsed + time.time() - t0}
        rows.append(row)
        print(f"[{a.name}] task {t}/{a.tasks} ({n_cls} cls) tr={tr_acc:.4f} te={m['test_acc']:.4f} ftle={m['ftleA_mean']:.2f} t={row['wall_time']:.1f}s", flush=True)
        torch.save({"model": model.state_dict(), "init_params": init_params, "rows": rows, "next_t": t + 1, "elapsed": row["wall_time"]}, run_dir / "ckpt.tmp")
        os.replace(run_dir / "ckpt.tmp", ckpt_path)
        pd.DataFrame(rows).to_csv(run_dir / "metrics.tmp", index=False)
        os.replace(run_dir / "metrics.tmp", run_dir / "metrics.csv")
    (run_dir / "DONE").write_text("ok\n")

if __name__ == "__main__":
    main()
