"""Resumable continual-learning run for the toy tasks (PLAN stages 1 and 2).

Every task derives its data and training randomness from (stage, seed, task), so No Intv.
and Reinit see the same task sequence and a resumed run continues deterministically.
FTLE is evaluated in float64 on a copy of the network: collapsed networks underflow in float32.
"""
import argparse
import copy
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lop.core import (MLP, ftle_a_svd, ftle_b, ftle_c, group_masks, hyperplane_task, layer_metrics,
                      sample_hyperplane, sample_xor)

ROOT = Path(__file__).resolve().parents[1]
STAGES = {
    "s1": {"idx": 1, "d": 2, "width": 10, "raw_every": 50, "raw_extra": {1, 250, 500, 1000}, "repr": {1, 500, 1000}},
    "s2": {"idx": 2, "d": 30, "width": 300, "raw_every": 10, "raw_extra": {1, 100, 200}, "repr": {1, 200, 1000}},
}
DEPTH, LR, EPOCHS, BATCH, N_TRAIN, N_TEST = 12, 0.01, 100, 100, 2000, 1000
CKPT_EVERY = 10


def task_seed(stage, seed, t):
    return STAGES[stage]["idx"] * 10_000_000_000 + seed * 10_000_000 + t


def build_model(cfg, device, init_gain=None):
    model = MLP(cfg["d"], cfg["width"], DEPTH).to(device)
    if init_gain is not None:
        for layer in model.hidden:
            torch.nn.init.xavier_normal_(layer.weight, gain=init_gain)
            torch.nn.init.zeros_(layer.bias)
    return model


def make_task(stage, seed, t, device, n_train=N_TRAIN):
    base = task_seed(stage, seed, t)
    gen = torch.Generator(device=device).manual_seed(base)
    if stage == "s1":
        cpu = torch.Generator().manual_seed(base)
        theta = float(torch.rand(1, generator=cpu)) * math.pi / 2
        tr = sample_xor(n_train, theta, device, gen=gen)
        te = sample_xor(N_TEST, theta, device, gen=gen)
        return tr, te, {"theta": theta}
    normal, th = hyperplane_task(STAGES[stage]["d"], device, gen)
    tr = sample_hyperplane(n_train, normal, th, device, gen=gen)
    te = sample_hyperplane(N_TEST, normal, th, device, gen=gen)
    return tr, te, {"normal": normal, "thresholds": th}


def finite_stats(v):
    ok = v[torch.isfinite(v)]
    if len(ok) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    q = torch.quantile(ok, torch.tensor([0.05, 0.95], device=ok.device, dtype=ok.dtype))
    return ok.mean().item(), ok.std().item(), q[0].item(), q[1].item()


def finite_mean(v):
    ok = v[torch.isfinite(v)]
    return ok.mean().item() if len(ok) else float("nan")


def evaluate(model, x, y, dist):
    net = copy.deepcopy(model).double()
    net.requires_grad_(False)
    x64 = x.double()
    a = ftle_a_svd(net, x64)
    b = ftle_b(net, x64)
    same, diff = ftle_c(net, x64, y)
    within, boundary = group_masks(dist.double())
    mean, std, p5, p95 = finite_stats(a)
    out = {
        "ftleA_mean": mean, "ftleA_std": std, "ftleA_p5": p5, "ftleA_p95": p95,
        "ftleA_mean_within": finite_mean(a[within]), "ftleA_mean_boundary": finite_mean(a[boundary]),
        "ftleB_mean": finite_mean(b), "ftleC_same_mean": finite_mean(same), "ftleC_diff_mean": finite_mean(diff),
        "ftleA_nonfinite_frac": 1 - torch.isfinite(a).double().mean().item(),
    }
    out.update(layer_metrics(net, x64, "tanh"))
    return out, a.cpu().numpy()


@torch.no_grad()
def accuracy(model, x, y):
    return (model(x).argmax(1) == y).float().mean().item()


def _mixup_batch(xb, yb, mode, soft_m=0.2, alpha=1.0):
    B = len(xb)
    if mode == "none":
        return xb, torch.nn.functional.one_hot(yb, 2).float()
    # Soft labels: primary 1-M, other M
    t1 = torch.full((B, 2), soft_m, device=xb.device)
    t1.scatter_(1, yb[:, None], 1.0 - soft_m)
    m = torch.distributions.Beta(alpha, alpha).sample((B,)).to(xb.device)
    if mode in ("intra_mixup", "intra_gmixup"):
        # Pair each sample with a random sample of the SAME class within the batch
        idx2 = torch.arange(B, device=xb.device)
        for cls in (0, 1):
            pos = torch.where(yb == cls)[0]
            if len(pos) > 1:
                idx2[pos] = pos[torch.randperm(len(pos), device=xb.device)]
        x2, y2 = xb[idx2], yb[idx2]
        t2 = t1[idx2]
    else:
        perm = torch.randperm(B, device=xb.device)
        x2, y2 = xb[perm], yb[perm]
        t2 = t1[perm]
    xm = m[:, None] * xb + (1.0 - m[:, None]) * x2
    ym = m[:, None] * t1 + (1.0 - m[:, None]) * t2
    if mode in ("gmixup", "intra_gmixup"):
        same = (yb == y2)
        if same.any():
            ms = m[same]
            ys = yb[same]
            yk = (1.0 - soft_m) + (soft_m / 2.0) - soft_m * (0.5 - ms).abs()
            ym_same = torch.stack([1.0 - yk, 1.0 - yk], dim=1)
            ym_same.scatter_(1, ys[:, None], yk[:, None])
            ym[same] = ym_same
    return xm, ym


def train_task(model, x, y, optimizer="sgd", lr=LR, momentum=0.0, epochs=EPOCHS,
               mixup_mode="none", mixup_m=0.2, mixup_alpha=1.0):
    if optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    for _ in range(epochs):
        for idx in torch.randperm(len(x), device=x.device).split(BATCH):
            xb, tb = _mixup_batch(x[idx], y[idx], mixup_mode, soft_m=mixup_m, alpha=mixup_alpha)
            loss = ((model(xb) - tb) ** 2).sum(1).mean() / 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return loss.item()


@torch.no_grad()
def save_repr(stage, model, info, run_dir, t, te, device):
    if stage == "s1":
        axis = torch.linspace(-1, 1, 101, device=device)
        gx, gy = torch.meshgrid(axis, axis, indexing="ij")
        grid = torch.stack([gx.flatten(), gy.flatten()], 1)
        c, s = math.cos(info["theta"]), math.sin(info["theta"])
        u, v = c * grid[:, 0] + s * grid[:, 1], -s * grid[:, 0] + c * grid[:, 1]
        np.savez(run_dir / f"repr_task{t}.npz", x=grid.cpu().numpy(), h=model.features(grid).cpu().numpy(),
                 y=(u * v > 0).long().cpu().numpy(), theta=info["theta"])
    else:
        x0, normal = te[0][0], info["normal"]
        s = torch.linspace(-0.5, 0.5, 2001, device=device)
        line = x0 + s[:, None] * normal
        out = model(line)
        np.savez(run_dir / f"line_task{t}.npz", s=s.cpu().numpy(), output=out.cpu().numpy(),
                 x0=x0.cpu().numpy(), normal=normal.cpu().numpy(), thresholds=info["thresholds"].cpu().numpy(),
                 proj0=(x0 @ normal).item())


def save_state(run_dir, model, rows, next_i, elapsed):
    tmp = run_dir / "ckpt.tmp"
    torch.save({"model": model.state_dict(), "rows": rows, "next_i": next_i, "elapsed": elapsed}, tmp)
    os.replace(tmp, run_dir / "ckpt.pt")
    csv_tmp = run_dir / "metrics.tmp"
    pd.DataFrame(rows).to_csv(csv_tmp, index=False)
    os.replace(csv_tmp, run_dir / "metrics.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=STAGES, required=True)
    ap.add_argument("--cond", choices=["nointv", "reinit"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tasks", type=int, required=True)
    ap.add_argument("--step", type=int, default=1, help="evaluate every step-th task (Reinit only)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--init-gain", type=float, default=None, help="Xavier-normal gain for hidden layers; default PyTorch init")
    ap.add_argument("--n-train", type=int, default=N_TRAIN)
    ap.add_argument("--optimizer", choices=["sgd", "adam"], default="sgd")
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--momentum", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--width", type=int, default=None, help="override hidden width (Stage 3 width sweep)")
    ap.add_argument("--mixup-mode", choices=["none", "mixup", "gmixup", "intra_mixup", "intra_gmixup"], default="none")
    ap.add_argument("--mixup-m", type=float, default=0.2)
    ap.add_argument("--mixup-alpha", type=float, default=1.0)
    ap.add_argument("--stop-after", type=int, default=0, help="exit after this many tasks in this process (test)")
    a = ap.parse_args()
    if a.step != 1 and a.cond != "reinit":
        ap.error("--step is only valid for reinit")

    cfg = {**STAGES[a.stage], "width": a.width if a.width is not None else STAGES[a.stage]["width"]}
    device = "cuda"
    run_dir = ROOT / "runs" / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "pid").write_text(f"{os.getpid()}\n")
    task_ids = list(range(a.step, a.tasks + 1, a.step))
    config = {**vars(a), "d_in": cfg["d"], "width": cfg["width"], "depth": DEPTH, "act": "tanh", "loss": "0.5*MSE sum over outputs",
              "batch": BATCH, "n_test": N_TEST,
              "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()}
    config_path = run_dir / "config.json"
    if not config_path.exists():
        config_path.write_text(json.dumps(config, indent=2))

    torch.manual_seed(cfg["idx"] * 1000 + a.seed)
    model = build_model(cfg, device, a.init_gain)
    rows, start_i, elapsed = [], 0, 0.0
    if (run_dir / "ckpt.pt").exists():
        state = torch.load(run_dir / "ckpt.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        rows, start_i, elapsed = state["rows"], state["next_i"], state["elapsed"]
    t0 = time.time()
    done_here = 0
    for i in range(start_i, len(task_ids)):
        t = task_ids[i]
        base = task_seed(a.stage, a.seed, t)
        tr, te, info = make_task(a.stage, a.seed, t, device, a.n_train)
        if a.cond == "reinit":
            torch.manual_seed(base + 200_000_000)
            model = build_model(cfg, device, a.init_gain)
        torch.manual_seed(base + 100_000_000)
        model.head.reset_parameters()
        pre, pre_a = evaluate(model, te[0], te[1], te[2])
        last_loss = train_task(model, tr[0], tr[1], optimizer=a.optimizer, lr=a.lr, momentum=a.momentum, epochs=a.epochs, mixup_mode=a.mixup_mode, mixup_m=a.mixup_m, mixup_alpha=a.mixup_alpha)
        post, post_a = evaluate(model, te[0], te[1], te[2])
        row = {"task": t, "train_acc": accuracy(model, tr[0], tr[1]), "test_acc": accuracy(model, te[0], te[1]),
               "last_batch_loss": last_loss, **pre, **{f"post_{k}": v for k, v in post.items()}}
        if a.stage == "s2":
            sub, sub_a = evaluate(model, tr[0][:N_TEST], tr[1][:N_TEST], tr[2][:N_TEST])
            row.update({"post_trainsub_ftleA_mean": sub["ftleA_mean"],
                        "post_trainsub_ftleA_mean_boundary": sub["ftleA_mean_boundary"]})
        row["wall_time"] = elapsed + time.time() - t0
        rows.append(row)
        if t in cfg["raw_extra"] or t % cfg["raw_every"] == 0:
            np.savez(run_dir / f"ftle_task{t}.npz", pre_A=pre_a, post_A=post_a, y=te[1].cpu().numpy(), dist=te[2].cpu().numpy())
        if a.seed == 0 and a.cond == "nointv" and t in cfg["repr"]:
            save_repr(a.stage, model, info, run_dir, t, te, device)
            torch.save(model.state_dict(), run_dir / f"model_task{t}.pt")
        done_here += 1
        if (i + 1) % CKPT_EVERY == 0 or i + 1 == len(task_ids) or done_here == a.stop_after:
            save_state(run_dir, model, rows, i + 1, elapsed + time.time() - t0)
        if done_here == a.stop_after:
            return
    (run_dir / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
