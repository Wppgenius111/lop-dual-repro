"""Stage 0 items 1-2: FTLE estimators vs sigma_w and finite-difference check (float64)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lop.core import MLP, ftle_a_power, ftle_a_svd, ftle_b, ftle_c, init_gaussian

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "s0_ftle"
FIG = ROOT / "vault_export" / "阶段0" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
SIGMAS = [0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0]
N_NETS, N_X, EPS = 5, 1000, 1e-4
device = "cuda"
rows, scatter_a, scatter_fd = [], [], []

for sigma in SIGMAS:
    for net in range(N_NETS):
        torch.manual_seed(1000 * net + int(sigma * 100))
        model = MLP(30, 300, 12).double().to(device)
        init_gaussian(model, sigma)
        model.requires_grad_(False)
        x = torch.randn(N_X, 30, device=device, dtype=torch.float64)
        a, v = ftle_a_svd(model, x, return_v=True)
        b = ftle_b(model, x)
        c = ftle_c(model, x)
        p = ftle_a_power(model, x, steps=20)
        with torch.no_grad():
            fd = torch.log((model.features(x + EPS * v) - model.features(x)).norm(dim=1) / EPS)
        stretch_err = (torch.exp(fd - a) - 1).abs()
        rows.append({
            "sigma_w": sigma, "net": net, "A_mean": a.mean().item(), "A_std": a.std().item(),
            "B_mean": b.mean().item(), "B_std": b.std().item(), "C_mean": c.mean().item(),
            "stretch_err_median": stretch_err.median().item(),
            "stretch_err_p99": stretch_err.quantile(0.99).item(),
            "stretch_err_max": stretch_err.max().item(),
            "lambda_abs_diff_max": (fd - a).abs().max().item(),
            "power_vs_svd_abs_p99": (p - a).abs().quantile(0.99).item(),
        })
        if net == 0:
            scatter_a.append(a.cpu().numpy())
            scatter_fd.append(fd.cpu().numpy())
        print(rows[-1], flush=True)

import pandas as pd
df = pd.DataFrame(rows)
df.to_csv(OUT / "ftle_vs_sigma.csv", index=False)
np.savez(OUT / "scatter.npz", sigma=np.array(SIGMAS), A=np.stack(scatter_a), FD=np.stack(scatter_fd))
g = df.groupby("sigma_w").mean(numeric_only=True)


def crossing(series):
    s, y = series.index.values, series.values
    for i in range(len(s) - 1):
        if y[i] < 0 <= y[i + 1]:
            return float(s[i] + (0 - y[i]) * (s[i + 1] - s[i]) / (y[i + 1] - y[i]))
    return None


summary = {
    "A_by_sigma": g.A_mean.to_dict(), "B_by_sigma": g.B_mean.to_dict(), "C_by_sigma": g.C_mean.to_dict(),
    "A_monotone": bool(np.all(np.diff(g.A_mean.values) > 0)),
    "B_monotone": bool(np.all(np.diff(g.B_mean.values) > 0)),
    "A_zero_crossing_sigma": crossing(g.A_mean), "B_zero_crossing_sigma": crossing(g.B_mean),
    "stretch_err_p99_worst": float(df.stretch_err_p99.max()),
    "stretch_err_max_worst": float(df.stretch_err_max.max()),
    "power_vs_svd_abs_p99_worst": float(df.power_vs_svd_abs_p99.max()),
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

fig, ax = plt.subplots(figsize=(6, 4))
for key, color in (("A", "C0"), ("B", "C1")):
    m, sd = g[f"{key}_mean"], g[f"{key}_std"]
    ax.plot(m.index, m, "o-", color=color, label=f"FTLE-{key}")
    ax.fill_between(m.index, m - sd, m + sd, color=color, alpha=0.2)
ax.axhline(0, color="k", lw=0.8, ls="--", label="y = 0")
ax.set(xlabel=r"$\sigma_w$", ylabel="mean FTLE (unnormalized)", title="12x300 tanh MLP, 5 nets, 1000 inputs")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "s0_fig1_FTLE随sigma_w.png", dpi=150)

fig, ax = plt.subplots(figsize=(5, 5))
A, FD = np.concatenate(scatter_a), np.concatenate(scatter_fd)
ax.scatter(A, FD, s=2, alpha=0.3)
lim = [min(A.min(), FD.min()), max(A.max(), FD.max())]
ax.plot(lim, lim, "k--", lw=0.8, label="y = x")
ax.set(xlabel="FTLE-A (SVD)", ylabel=r"finite difference ($\epsilon=10^{-4}$)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "s0_fig2_估计器核对.png", dpi=150)
