"""Stage 0 item 3: numerical check of Theorem 3.1.1 (Eq. 7).

f = 1/2 ||WH-Y||^2 + lW/2 ||W||^2 + lH/(2n) ||H - H0_perp||^2.
H0_perp = projection of fixed random H0 off the row space of W, recomputed each step and
treated as constant in the gradient (the supplement with the proof is not in our PDF).
Two H0 variants: raw (literal) and class-centred (diagnostic).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "s0_ufm"
FIG = ROOT / "vault_export" / "阶段0" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
D, N, LW, LH = 16, 50, 1e-2, 1e-2
MAX_STEPS, LR, BETA, TOL = 400000, 2e-3, 0.9, 1e-9
device = "cuda"
dt = torch.float64


def perp(W, H0):
    _, s, vh = torch.linalg.svd(W, full_matrices=False)
    basis = vh[s > 1e-3 * s[0]]
    return H0 - basis.T @ (basis @ H0)


def solve(seed, centred):
    torch.manual_seed(seed)
    labels = torch.cat([torch.zeros(N), torch.ones(N)]).long().to(device)
    Y = torch.nn.functional.one_hot(labels, 2).T.to(dt)
    H0 = torch.randn(D, 2 * N, device=device, dtype=dt) / D ** 0.5
    if centred:
        for k in (0, 1):
            H0[:, labels == k] -= H0[:, labels == k].mean(1, keepdim=True)
    W = torch.randn(2, D, device=device, dtype=dt) / D ** 0.5
    H = H0.clone()
    vW, vH = torch.zeros_like(W), torch.zeros_like(H)
    grad_norm = float("inf")
    for step in range(MAX_STEPS):
        P = perp(W, H0)
        R = W @ H - Y
        gW = R @ H.T + LW * W
        gH = W.T @ R + LH / N * (H - P)
        grad_norm = max(gW.norm().item(), gH.norm().item())
        if grad_norm < TOL:
            break
        vW = BETA * vW - LR * gW
        vH = BETA * vH - LR * gH
        W, H = W + vW, H + vH
    wA, wB = W[0], W[1]
    cos = (torch.dot(wA, wB) / (wA.norm() * wB.norm())).item()
    ratios = []
    for k in (0, 1):
        w = W[k]
        coef = (H[:, labels == k].T @ w) / w.norm()
        ratios.append(coef.abs() / w.norm())
    ratios = torch.cat(ratios)
    target = (LW / LH) ** 0.5
    err = (ratios - target).abs() / target
    res = {
        "seed": seed, "H0": "class_centred" if centred else "raw", "steps": step + 1,
        "grad_norm": grad_norm, "cos_wA_wB": cos, "ratio_mean": ratios.mean().item(),
        "rel_err_mean": err.mean().item(), "rel_err_max": err.max().item(),
        "pass_cos": cos < -0.99, "pass_ratio_max": err.max().item() < 0.05,
    }
    return res, W.cpu().numpy(), H.cpu().numpy(), labels.cpu().numpy()


results = []
for centred in (False, True):
    for seed in range(3):
        res, W, H, labels = solve(seed, centred)
        results.append(res)
        print(res, flush=True)
        if seed == 0:
            np.savez(OUT / f"solution_{res['H0']}.npz", W=W, H=H, labels=labels)
            u = W[0] / np.linalg.norm(W[0])
            rest = H - np.outer(u, u @ H)
            v = np.linalg.svd(rest, full_matrices=False)[0][:, 0]
            fig, ax = plt.subplots(figsize=(5, 5))
            for k, c in ((0, "C0"), (1, "C1")):
                ax.scatter(u @ H[:, labels == k], v @ H[:, labels == k], s=12, c=c, label=f"h, class {'AB'[k]}")
                ax.annotate("", xy=(u @ W[k], v @ W[k]), xytext=(0, 0), arrowprops=dict(color=c, width=1.5))
            ax.axvline(0, color="k", lw=0.5)
            ax.set(xlabel=r"along $w_A$", ylabel="top PC orthogonal to $w_A$", title=f"UFM solution (H0: {res['H0']})")
            ax.legend()
            fig.tight_layout()
            if not centred:
                fig.savefig(FIG / "s0_fig3_UFM解.png", dpi=150)
            else:
                fig.savefig(OUT / "UFM解_class_centred.png", dpi=150)
(OUT / "summary.json").write_text(json.dumps(results, indent=2))
