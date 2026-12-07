import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BRAIN = Path("/Users/jinpinggenius/.gemini/antigravity/brain/1bd069d8-b3e0-464c-a3c1-8d943ec7d5cf/scratch")
S4_S5 = BRAIN / "export_s4_s5"
S1B = BRAIN / "export_s1b"
S2 = BRAIN / "export_s2_s5"
PROJ = Path("/Users/jinpinggenius/Library/Mobile Documents/iCloud~md~obsidian/Documents/AI_research_Vault/04_Projects/实验/06_可持续性学习_LoP双类型复现")
S4_OUT = PROJ / "阶段4"
S5_OUT = PROJ / "阶段5"
(S4_OUT / "figures").mkdir(parents=True, exist_ok=True)
(S5_OUT / "figures").mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["PingFang SC", "Noto Sans CJK SC", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.labelsize": 9.5,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#6b7e85",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#dce5e8",
    "grid.linewidth": 0.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "pdf.fonttype": 42,
    "savefig.dpi": 150,
    "savefig.facecolor": "white",
})

PRIMARY = "#126683"
CONTRAST = "#9d5936"
GRAY = "#8a9aa0"
ACCENT = "#2e7d32"
PURPLE = "#6b4c9a"
ORANGE = "#d97706"
PINK = "#be185d"

seeds3 = [0, 1, 2]

def load_s4(stage, cond, s):
    if cond == "nointv":
        p = (S1B / f"s1b_formal_nointv_seed{s}") if stage == "s1" else (S2 / f"s2_nointv_seed{s}")
    elif cond == "reinit":
        p = (S1B / f"s1b_formal_reinit_seed{s}") if stage == "s1" else (S2 / f"s2_reinit_seed{s}")
    else:
        p = S4_S5 / f"s4_{stage}_{cond}_seed{s}"
    return pd.read_csv(p / "metrics.csv")

CONDS = [
    ("nointv", "No Intv.", GRAY, "--"),
    ("reinit", "Reinit", "#4b5563", ":"),
    ("mixup", "Mixup", ORANGE, "-."),
    ("gmixup", "G-Mixup", PRIMARY, "-"),
    ("intra_mixup", "仅类内 Mixup", PINK, "--"),
    ("intra_gmixup", "仅类内 G-Mixup", PURPLE, "-."),
    ("reinit_gmixup", "Reinit + G-Mixup", ACCENT, ":"),
]

# ==================== STAGE 4 ====================
s4_rows = []
s4_stats = {"s1": {}, "s2": {}}

for stage, tail_frac, n_tasks in [("s1", 0.2, 1000), ("s2", 0.2, 200)]:
    cutoff = int(n_tasks * (1 - tail_frac))
    for cond, lbl, *_ in CONDS:
        dfs = [load_s4(stage, cond, s) for s in seeds3]
        trs = [float(df[df["task"] > cutoff]["train_acc"].mean()) for df in dfs]
        tes = [float(df[df["task"] > cutoff]["test_acc"].mean()) for df in dfs]
        fts = [float(df[df["task"] > cutoff]["ftleA_mean"].mean()) for df in dfs]
        ft_min = float(min(df["ftleA_mean"].min() for df in dfs))
        ft_max = float(max(df["ftleA_mean"].max() for df in dfs))
        rec = {
            "stage": stage, "cond": cond, "label": lbl, "n_seeds": 3,
            "last20_train_mean": round(float(np.mean(trs)), 4), "last20_train_std": round(float(np.std(trs, ddof=1)), 4),
            "last20_test_mean": round(float(np.mean(tes)), 4), "last20_test_std": round(float(np.std(tes, ddof=1)), 4),
            "last20_ftleA_mean": round(float(np.mean(fts)), 3), "last20_ftleA_std": round(float(np.std(fts, ddof=1)), 3),
            "ftleA_global_min": round(ft_min, 3), "ftleA_global_max": round(ft_max, 3),
        }
        s4_rows.append(rec)
        s4_stats[stage][cond] = rec

pd.DataFrame(s4_rows).to_csv(S4_OUT / "数据_阶段4_GMixup消融_2026-12-03.csv", index=False)

def smooth_curve(df, col, stage):
    if stage == "s1" and len(df) > 200:
        d = df.copy()
        d["x"] = ((d["task"] - 1) // 50) * 50 + 25
        g = d.groupby("x")[col].mean()
        return g.index.values, g.values
    return df["task"].values, df[col].values

# s4_fig1: Test accuracy comparison (7 conditions, 2 panels)
fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
for ax, stage, tag, xlabel in [(axes[0], "s1", "(a)", "2D XOR 任务序号（每 50 任务均值）"),
                               (axes[1], "s2", "(b)", "30D 超平面任务序号")]:
    for cond, lbl, c, ls in CONDS:
        dfs = [load_s4(stage, cond, s) for s in seeds3]
        xs, ys = zip(*[smooth_curve(df, "test_acc", stage) for df in dfs])
        arr = np.stack(ys, axis=0)
        m, sd = arr.mean(0), arr.std(0, ddof=1)
        lw = 2.0 if cond == "gmixup" else 1.3
        ax.plot(xs[0], m, color=c, ls=ls, lw=lw, label=lbl)
        ax.fill_between(xs[0], m - sd, m + sd, color=c, alpha=0.10)
    ax.set_xlabel(xlabel); ax.set_ylabel("测试准确率")
    ax.set_ylim(0.45, 1.02)
    ax.text(-0.12, 1.05, tag, transform=ax.transAxes, fontweight="bold")
axes[0].legend(frameon=False, loc="lower left", ncol=2, fontsize=7.5)
fig.tight_layout(); fig.savefig(S4_OUT / "figures" / "s4_fig1_准确率对比.png"); plt.close(fig)

# s4_fig2: FTLE over tasks (No Intv., Mixup, G-Mixup)
fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.5))
for ax, stage, tag, xlabel in [(axes[0], "s1", "(a)", "2D XOR 任务序号"),
                               (axes[1], "s2", "(b)", "30D 超平面任务序号")]:
    ax.axhspan(-5, 5, color="#dce5e8", alpha=0.45, label="目标稳定带 [-5, 5]")
    for cond, lbl, c, ls in [("nointv", "No Intv.", GRAY, "--"), ("mixup", "Mixup", ORANGE, "-."), ("gmixup", "G-Mixup", PRIMARY, "-")]:
        dfs = [load_s4(stage, cond, s) for s in seeds3]
        xs, ys = zip(*[smooth_curve(df, "ftleA_mean", stage) for df in dfs])
        arr = np.stack(ys, axis=0)
        m, sd = arr.mean(0), arr.std(0, ddof=1)
        ax.plot(xs[0], m, color=c, ls=ls, lw=1.7, label=lbl)
        ax.fill_between(xs[0], m - sd, m + sd, color=c, alpha=0.15)
    ax.axhline(0, color="#444444", ls=":", lw=0.8)
    ax.set_xlabel(xlabel); ax.set_ylabel("训练前平均 FTLE-A")
    ax.text(-0.12, 1.05, tag, transform=ax.transAxes, fontweight="bold")
axes[0].legend(frameon=False, loc="lower left", fontsize=8)
fig.tight_layout(); fig.savefig(S4_OUT / "figures" / "s4_fig2_FTLE随任务.png"); plt.close(fig)

# s4_fig3: Intra-only ablation (accuracy and FTLE, 2 panels)
fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.5))
for stage, prefix, mk in [("s1", "s1 ", "o"), ("s2", "s2 ", "s")]:
    for cond, lbl, c, ls in [("intra_mixup", "仅类内 Mixup", CONTRAST, "--"), ("intra_gmixup", "仅类内 G-Mixup", PRIMARY, "-")]:
        dfs = [load_s4(stage, cond, s) for s in seeds3]
        for ax, col, ylabel, tag in [(axes[0], "test_acc", "测试准确率", "(a)"), (axes[1], "ftleA_mean", "训练前平均 FTLE-A", "(b)")]:
            xs, ys = zip(*[smooth_curve(df, col, stage) for df in dfs])
            x_norm = xs[0] / (1000.0 if stage == "s1" else 200.0) * 100.0
            arr = np.stack(ys, axis=0)
            m, sd = arr.mean(0), arr.std(0, ddof=1)
            ax.plot(x_norm, m, color=c, ls=ls, lw=1.5, alpha=0.95 if stage == "s1" else 0.75,
                    marker=mk, markevery=max(1, len(x_norm)//8), ms=3.5, label=f"{prefix}{lbl}")
            ax.fill_between(x_norm, m - sd, m + sd, color=c, alpha=0.10)
            ax.set_xlabel("任务进度 (%)"); ax.set_ylabel(ylabel)
            ax.text(-0.12, 1.05, tag, transform=ax.transAxes, fontweight="bold")
axes[0].legend(frameon=False, loc="lower left", fontsize=7.5)
fig.tight_layout(); fig.savefig(S4_OUT / "figures" / "s4_fig3_消融.png"); plt.close(fig)

# ==================== STAGE 5 FULL (CIFAR-100) ====================
c_methods = [
    ("nointv", "No Intv.", GRAY, "--", "o"),
    ("reinit", "Reinit", ACCENT, "-.", "^"),
    ("gmixup", "G-Mixup", PRIMARY, "-", "s"),
    ("reinit_gmixup", "Reinit + G-Mixup", CONTRAST, ":", "D"),
]
blocks = [(1, 4), (5, 8), (9, 12), (13, 16), (17, 20)]

c100_stats = {"025x_3seeds": {}, "100x_seed0": {}}
c5_rows = []
for m_key, lbl, *_ in c_methods:
    dfs_025 = [pd.read_csv(S4_S5 / f"s5_c100_025x_{m_key}_s{s}" / "metrics.csv") for s in seeds3]
    df_100 = pd.read_csv(S4_S5 / f"s5_c100_100x_{m_key}_s0" / "metrics.csv")
    rec25 = {}
    for a, b in blocks:
        vals = [float(d[(d["task"] >= a) & (d["task"] <= b)]["test_acc"].mean()) for d in dfs_025]
        rec25[f"{a}-{b}_mean"] = round(float(np.mean(vals)), 4)
        rec25[f"{a}-{b}_std"] = round(float(np.std(vals, ddof=1)), 4)
    t20_te = [float(d.iloc[-1]["test_acc"]) for d in dfs_025]
    t20_ft = [float(d.iloc[-1]["ftleA_mean"]) for d in dfs_025]
    rec25["final_t20_test_mean"] = round(float(np.mean(t20_te)), 4)
    rec25["final_t20_test_std"] = round(float(np.std(t20_te, ddof=1)), 4)
    rec25["final_t20_ftleA_mean"] = round(float(np.mean(t20_ft)), 3)
    rec25["final_t20_ftleA_std"] = round(float(np.std(t20_ft, ddof=1)), 3)
    c100_stats["025x_3seeds"][m_key] = rec25
    c5_rows.append({"model": "0.25x_ResNet18_3seeds", "method": m_key, **rec25})

    rec100 = {f"{a}-{b}_mean": round(float(df_100[(df_100["task"] >= a) & (df_100["task"] <= b)]["test_acc"].mean()), 4) for a, b in blocks}
    rec100["final_t20_test_mean"] = round(float(df_100.iloc[-1]["test_acc"]), 4)
    rec100["final_t20_ftleA_mean"] = round(float(df_100.iloc[-1]["ftleA_mean"]), 3)
    c100_stats["100x_seed0"][m_key] = rec100
    c5_rows.append({"model": "1.0x_ResNet18_seed0", "method": m_key, **rec100})

pd.DataFrame(c5_rows).to_csv(S5_OUT / "数据_阶段5_CIFAR100_汇总_2026-12-03.csv", index=False)

# s5_fig1_full: 2 panels (0.25x 3 seeds, 1.0x seed 0)
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7), sharey=True)
paper_x = [2.5, 6.5, 10.5, 14.5, 18.5]
# (a) 0.25x 3 seeds
ax = axes[0]
for m_key, lbl, c, ls, mk in c_methods:
    dfs = [pd.read_csv(S4_S5 / f"s5_c100_025x_{m_key}_s{s}" / "metrics.csv") for s in seeds3]
    arr = np.stack([d["test_acc"].values for d in dfs], axis=0)
    m, sd = arr.mean(0), arr.std(0, ddof=1)
    ax.plot(dfs[0]["task"], m, color=c, lw=1.6, ls=ls, marker=mk, ms=3, label=lbl)
    ax.fill_between(dfs[0]["task"], m - sd, m + sd, color=c, alpha=0.14)
ax.scatter(paper_x, [0.927, 0.812, 0.754, 0.708, 0.661], color=GRAY, marker="x", s=34, lw=1.2, label="论文表3 No Intv.")
ax.scatter(paper_x, [0.932, 0.825, 0.772, 0.732, 0.697], color=PRIMARY, marker="+", s=46, lw=1.4, label="论文表3 G-Mixup")
ax.set_xlabel("增量任务序号（0.25× ResNet-18，n=3）"); ax.set_ylabel("测试准确率（全部已学类）")
ax.set_ylim(0.64, 0.98); ax.text(-0.12, 1.05, "(a)", transform=ax.transAxes, fontweight="bold")
ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=7.2)

# (b) 1.0x seed 0
ax = axes[1]
for m_key, lbl, c, ls, mk in c_methods:
    d = pd.read_csv(S4_S5 / f"s5_c100_100x_{m_key}_s0" / "metrics.csv")
    ax.plot(d["task"], d["test_acc"], color=c, lw=1.6, ls=ls, marker=mk, ms=3, label=lbl)
ax.scatter(paper_x, [0.907, 0.847, 0.812, 0.778, 0.743], color=GRAY, marker="x", s=34, lw=1.2, label="论文表4 No Intv.")
ax.scatter(paper_x, [0.928, 0.864, 0.832, 0.800, 0.768], color=PRIMARY, marker="+", s=46, lw=1.4, label="论文表4 G-Mixup")
ax.set_xlabel("增量任务序号（1.0× ResNet-18，seed 0）")
ax.text(-0.10, 1.05, "(b)", transform=ax.transAxes, fontweight="bold")
ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=7.2)
fig.tight_layout(); fig.savefig(S5_OUT / "figures" / "s5_fig1_CIFAR100准确率曲线_全量.png"); plt.close(fig)

# s5_fig2_full: FTLE-A (2 panels)
fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.4), sharey=True)
ax = axes[0]
for m_key, lbl, c, ls, mk in c_methods:
    dfs = [pd.read_csv(S4_S5 / f"s5_c100_025x_{m_key}_s{s}" / "metrics.csv") for s in seeds3]
    arr = np.stack([d["ftleA_mean"].values for d in dfs], axis=0)
    m, sd = arr.mean(0), arr.std(0, ddof=1)
    ax.plot(dfs[0]["task"], m, color=c, lw=1.5, ls=ls, marker=mk, ms=2.8, label=lbl)
    ax.fill_between(dfs[0]["task"], m - sd, m + sd, color=c, alpha=0.14)
ax.set_xlabel("任务序号（0.25× ResNet-18，n=3）"); ax.set_ylabel("FTLE-A（幂迭代）")
ax.text(-0.12, 1.05, "(a)", transform=ax.transAxes, fontweight="bold")
ax.legend(frameon=False, loc="lower right", fontsize=7.8)

ax = axes[1]
for m_key, lbl, c, ls, mk in c_methods:
    d = pd.read_csv(S4_S5 / f"s5_c100_100x_{m_key}_s0" / "metrics.csv")
    ax.plot(d["task"], d["ftleA_mean"], color=c, lw=1.5, ls=ls, marker=mk, ms=2.8, label=lbl)
ax.set_xlabel("任务序号（1.0× ResNet-18，seed 0）")
ax.text(-0.10, 1.05, "(b)", transform=ax.transAxes, fontweight="bold")
fig.tight_layout(); fig.savefig(S5_OUT / "figures" / "s5_fig2_CIFAR100_FTLE_全量.png"); plt.close(fig)

print(json.dumps({"stage4": s4_stats, "stage5": c100_stats}, indent=2, ensure_ascii=False))
