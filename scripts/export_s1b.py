import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRATCH = Path("/Users/jinpinggenius/.gemini/antigravity/brain/1bd069d8-b3e0-464c-a3c1-8d943ec7d5cf/scratch/export_s1b")
OUT_DIR = Path("/Users/jinpinggenius/Library/Mobile Documents/iCloud~md~obsidian/Documents/AI_research_Vault/04_Projects/实验/06_可持续性学习_LoP双类型复现/阶段1")
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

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

seeds = [0, 1, 2, 3, 4]
ni_dfs = [pd.read_csv(SCRATCH / f"s1b_formal_nointv_seed{s}" / "metrics.csv") for s in seeds]
ri_dfs = [pd.read_csv(SCRATCH / f"s1b_formal_reinit_seed{s}" / "metrics.csv") for s in seeds]

def group_df(df):
    d = df.copy()
    d["group"] = ((d["task"] - 1) // 50) + 1
    return d.groupby("group").mean(numeric_only=True).reset_index()

ni_grp = [group_df(df) for df in ni_dfs]
ri_grp = [group_df(df) for df in ri_dfs]
groups = ni_grp[0]["group"].values

def ms(dfs, col):
    arr = np.stack([d[col].values for d in dfs], axis=0)
    return arr.mean(axis=0), arr.std(axis=0, ddof=1)

# Export CSV
rows = []
for i, g in enumerate(groups):
    r = {"group": int(g), "task_range": f"{(g-1)*50+1}-{g*50}"}
    for col in ["train_acc", "test_acc", "ftleA_mean", "ftleA_mean_within", "ftleA_mean_boundary",
                "ftleB_mean", "ftleC_same_mean", "ftleC_diff_mean", "sat_frac", "eff_rank", "weight_norm"]:
        m, s = ms(ni_grp, col)
        r[f"nointv_{col}_mean"] = round(float(m[i]), 5)
        r[f"nointv_{col}_std"] = round(float(s[i]), 5)
    for col in ["train_acc", "test_acc", "ftleA_mean"]:
        m, s = ms(ri_grp, col)
        r[f"reinit_{col}_mean"] = round(float(m[i]), 5)
        r[f"reinit_{col}_std"] = round(float(s[i]), 5)
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT_DIR / "数据_阶段1b_Type1Toy正式_2026-11-27.csv", index=False)

def fmt(vals):
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "per_seed": [float(v) for v in vals]}

last100_tr = [df[df["task"] > 900]["train_acc"].mean() for df in ni_dfs]
last100_te = [df[df["task"] > 900]["test_acc"].mean() for df in ni_dfs]
last100_gap = [abs(a - b) for a, b in zip(last100_tr, last100_te)]
sp_seeds = [float(spearmanr(df["task"], df["ftleA_mean"]).statistic) for df in ni_dfs]
sp_mean = float(spearmanr(ni_dfs[0]["task"].values, np.mean([df["ftleA_mean"].values for df in ni_dfs], axis=0)).statistic)

stats = {
    "last100_train_acc": fmt(last100_tr),
    "last100_test_acc": fmt(last100_te),
    "last100_acc_gap": fmt(last100_gap),
    "first50_ftleA": fmt([df[df["task"] <= 50]["ftleA_mean"].mean() for df in ni_dfs]),
    "last100_ftleA": fmt([df[df["task"] > 900]["ftleA_mean"].mean() for df in ni_dfs]),
    "first50_within": fmt([df[df["task"] <= 50]["ftleA_mean_within"].mean() for df in ni_dfs]),
    "last100_within": fmt([df[df["task"] > 900]["ftleA_mean_within"].mean() for df in ni_dfs]),
    "first50_boundary": fmt([df[df["task"] <= 50]["ftleA_mean_boundary"].mean() for df in ni_dfs]),
    "last100_boundary": fmt([df[df["task"] > 900]["ftleA_mean_boundary"].mean() for df in ni_dfs]),
    "spearman_ftleA_per_seed": fmt(sp_seeds),
    "spearman_ftleA_mean_curve": sp_mean,
    "reinit_min_train_acc": float(min(df["train_acc"].min() for df in ri_dfs)),
    "reinit_min_test_acc": float(min(df["test_acc"].min() for df in ri_dfs)),
    "reinit_mean_test_acc": fmt([df["test_acc"].mean() for df in ri_dfs]),
    "reinit_mean_ftleA": fmt([df["ftleA_mean"].mean() for df in ri_dfs]),
    "first50_sat": fmt([df[df["task"] <= 50]["sat_frac"].mean() for df in ni_dfs]),
    "last100_sat": fmt([df[df["task"] > 900]["sat_frac"].mean() for df in ni_dfs]),
    "first50_rank": fmt([df[df["task"] <= 50]["eff_rank"].mean() for df in ni_dfs]),
    "last100_rank": fmt([df[df["task"] > 900]["eff_rank"].mean() for df in ni_dfs]),
    "first50_wnorm": fmt([df[df["task"] <= 50]["weight_norm"].mean() for df in ni_dfs]),
    "last100_wnorm": fmt([df[df["task"] > 900]["weight_norm"].mean() for df in ni_dfs]),
    "spearman_sat_vs_ftleA": fmt([float(spearmanr(df["sat_frac"], df["ftleA_mean"]).statistic) for df in ni_dfs]),
    "wall_time_nointv_sec": [float(df["wall_time"].iloc[-1]) for df in ni_dfs],
    "wall_time_reinit_sec": [float(df["wall_time"].iloc[-1]) for df in ri_dfs],
}

# Fig 1
fig, ax = plt.subplots(figsize=(5.5, 3.4))
m_tr, s_tr = ms(ni_grp, "train_acc")
m_te, s_te = ms(ni_grp, "test_acc")
rm_te, rs_te = ms(ri_grp, "test_acc")
ax.plot(groups, m_tr, color=PRIMARY, lw=1.6, marker="o", ms=3, label="No Intv. 训练准确率")
ax.fill_between(groups, m_tr - s_tr, m_tr + s_tr, color=PRIMARY, alpha=0.15)
ax.plot(groups, m_te, color=CONTRAST, lw=1.6, ls="-.", marker="s", ms=3, label="No Intv. 测试准确率")
ax.fill_between(groups, m_te - s_te, m_te + s_te, color=CONTRAST, alpha=0.15)
ax.plot(groups, rm_te, color=GRAY, lw=1.4, ls="--", marker="^", ms=3, label="Reinit 测试准确率")
ax.fill_between(groups, rm_te - rs_te, rm_te + rs_te, color=GRAY, alpha=0.15)
ax.axhline(0.7, color=CONTRAST, ls=":", lw=1.0, alpha=0.8)
ax.text(12.0, 0.715, "Type-1 判据上限 (0.70)", color=CONTRAST, fontsize=8)
ax.axhline(0.9, color=GRAY, ls=":", lw=1.0, alpha=0.8)
ax.annotate(f"末 100 任务测试 {np.mean(last100_te):.3f}", xy=(20, m_te[-1]), xytext=(12.2, 0.48),
            arrowprops=dict(arrowstyle="->", color=CONTRAST, lw=0.8), fontsize=8, color=CONTRAST)
ax.set_xlabel("任务组（每组 50 个任务）"); ax.set_ylabel("准确率")
ax.set_xlim(1, 20.5); ax.set_ylim(0.42, 1.03)
ax.legend(frameon=False, loc="center left", fontsize=8)
fig.tight_layout(); fig.savefig(FIG_DIR / "s1b_fig1_准确率.png"); plt.close(fig)

# Fig 2
fig, ax = plt.subplots(figsize=(5.5, 3.4))
bins = np.linspace(-55, 6, 75)
dist_info = {}
for t, c in [(1, GRAY), (250, "#5ca4b8"), (500, PRIMARY), (1000, CONTRAST)]:
    vals = np.concatenate([np.load(SCRATCH / f"s1b_formal_nointv_seed{s}" / f"ftle_task{t}.npz")["pre_A"] for s in seeds])
    vals = vals[np.isfinite(vals)]
    dist_info[t] = {"mean": float(vals.mean()), "p5": float(np.percentile(vals, 5)), "p95": float(np.percentile(vals, 95))}
    ax.hist(vals, bins=bins, density=True, histtype="stepfilled", alpha=0.22, color=c)
    ax.hist(vals, bins=bins, density=True, histtype="step", lw=1.5, color=c, label=f"任务 {t}（均值 {vals.mean():.1f}）")
ax.axvline(0, color="#444444", ls=":", lw=1.0)
ax.set_xlabel("训练前 FTLE-A"); ax.set_ylabel("概率密度")
ax.legend(frameon=False, loc="upper left", fontsize=8)
fig.tight_layout(); fig.savefig(FIG_DIR / "s1b_fig2_FTLE分布.png"); plt.close(fig)
stats["ftle_dist_pooled"] = dist_info

# Fig 3
fig, ax = plt.subplots(figsize=(5.5, 3.4))
for col, lbl, c, ls, mk in [
    ("ftleA_mean", "总体 FTLE-A", PRIMARY, "-", "o"),
    ("ftleA_mean_within", "类内样本（最远 50%）", CONTRAST, "--", "s"),
    ("ftleA_mean_boundary", "近边界样本（最近 20%）", ACCENT, "-.", "^"),
]:
    m, s = ms(ni_grp, col)
    ax.plot(groups, m, color=c, lw=1.5, ls=ls, marker=mk, ms=3, label=lbl)
    ax.fill_between(groups, m - s, m + s, color=c, alpha=0.14)
rm_f, _ = ms(ri_grp, "ftleA_mean")
ax.plot(groups, rm_f, color=GRAY, lw=1.2, ls=":", label="Reinit 总体 FTLE-A")
ax.axhline(0, color="#444444", ls=":", lw=0.8)
ax.set_xlabel("任务组（每组 50 个任务）"); ax.set_ylabel("训练前平均 FTLE-A")
ax.legend(frameon=False, loc="lower left", fontsize=8)
fig.tight_layout(); fig.savefig(FIG_DIR / "s1b_fig3_FTLE均值_类内vs边界.png"); plt.close(fig)

# Fig 4
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1))
ax = axes[0]
m_sat, s_sat = ms(ni_grp, "sat_frac"); m_ft, _ = ms(ni_grp, "ftleA_mean")
l1, = ax.plot(groups, m_sat * 100, color=PRIMARY, lw=1.5, marker="o", ms=2.5)
ax.fill_between(groups, (m_sat - s_sat) * 100, (m_sat + s_sat) * 100, color=PRIMARY, alpha=0.15)
ax.set_xlabel("任务组（每组 50 个任务）"); ax.set_ylabel("tanh 饱和比例 (%)", color=PRIMARY)
ax2 = ax.twinx(); ax2.spines["top"].set_visible(False)
l2, = ax2.plot(groups, m_ft, color=CONTRAST, lw=1.4, ls="--")
ax2.set_ylabel("FTLE-A 均值", color=CONTRAST)
ax.legend([l1, l2], ["饱和比例 (%)", "FTLE-A 均值"], frameon=False, loc="center right", fontsize=7.5)
ax.text(-0.18, 1.05, "(a)", transform=ax.transAxes, fontweight="bold")

ax = axes[1]
m_rk, s_rk = ms(ni_grp, "eff_rank")
ax.plot(groups, m_rk, color=PRIMARY, lw=1.5, marker="s", ms=2.5)
ax.fill_between(groups, m_rk - s_rk, m_rk + s_rk, color=PRIMARY, alpha=0.15)
ax.set_xlabel("任务组（每组 50 个任务）"); ax.set_ylabel("表征有效秩")
ax.text(-0.18, 1.05, "(b)", transform=ax.transAxes, fontweight="bold")

ax = axes[2]
m_wn, s_wn = ms(ni_grp, "weight_norm")
ax.plot(groups, m_wn, color=PRIMARY, lw=1.5, marker="^", ms=2.5)
ax.fill_between(groups, m_wn - s_wn, m_wn + s_wn, color=PRIMARY, alpha=0.15)
ax.set_xlabel("任务组（每组 50 个任务）"); ax.set_ylabel("权重 L2 范数")
ax.text(-0.18, 1.05, "(c)", transform=ax.transAxes, fontweight="bold")
fig.tight_layout(); fig.savefig(FIG_DIR / "s1b_fig4_其他指标.png"); plt.close(fig)

# Fig 5
fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2))
pca_info = {}
for ax, t, tag in zip(axes, [1, 500, 1000], ["(a)", "(b)", "(c)"]):
    z = np.load(SCRATCH / "s1b_formal_nointv_seed0" / f"repr_task{t}.npz")
    h, y = z["h"], z["y"]
    hc = h - h.mean(axis=0, keepdims=True)
    _, S, Vt = np.linalg.svd(hc, full_matrices=False)
    proj = hc @ Vt[:2].T
    var_ratio = (S ** 2) / ((S ** 2).sum() + 1e-30)
    pca_info[t] = {"pc1_var": float(var_ratio[0]), "pc2_var": float(var_ratio[1]), "total_std": float(np.sqrt((hc ** 2).sum(axis=1).mean()))}
    idx = np.arange(0, len(y), 4)
    for cls, col, lbl in [(0, PRIMARY, "类 0"), (1, CONTRAST, "类 1")]:
        m = y[idx] == cls
        ax.scatter(proj[idx][m, 0], proj[idx][m, 1], s=3, alpha=0.35, color=col, edgecolors="none", label=lbl)
    ax.set_xlabel(f"PC1 ({var_ratio[0]*100:.1f}%)"); ax.set_ylabel(f"PC2 ({var_ratio[1]*100:.1f}%)")
    ax.text(0.03, 0.93, f"{tag} 任务 {t}（离散度 {pca_info[t]['total_std']:.2f}）", transform=ax.transAxes, fontweight="bold", fontsize=8.2)
    if t == 1:
        ax.legend(frameon=False, markerscale=2.5, loc="lower right", fontsize=8)
fig.tight_layout(); fig.savefig(FIG_DIR / "s1b_fig5_表征坍缩示意.png"); plt.close(fig)
stats["pca_seed0"] = pca_info

print(json.dumps(stats, indent=2, ensure_ascii=False))
