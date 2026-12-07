import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRATCH = Path("/Users/jinpinggenius/.gemini/antigravity/brain/1bd069d8-b3e0-464c-a3c1-8d943ec7d5cf/scratch/s1_data")
OUT_DIR = Path("/Users/jinpinggenius/Library/Mobile Documents/iCloud~md~obsidian/Documents/AI_research_Vault/04_Projects/实验/06_可持续性学习_LoP双类型复现/阶段1")
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Apply SOP学习笔记档 style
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
nointv_dfs = [pd.read_csv(SCRATCH / f"s1_nointv_seed{s}" / "metrics.csv") for s in seeds]
reinit_dfs = [pd.read_csv(SCRATCH / f"s1_reinit_seed{s}" / "metrics.csv") for s in seeds]

# Group every 50 tasks (20 groups: 1..20)
def group_df(df):
    d = df.copy()
    d["group"] = ((d["task"] - 1) // 50) + 1
    return d.groupby("group").mean(numeric_only=True).reset_index()

ni_grp = [group_df(df) for df in nointv_dfs]
ri_grp = [group_df(df) for df in reinit_dfs]

groups = ni_grp[0]["group"].values
def mean_std(dfs, col):
    arr = np.stack([d[col].values for d in dfs], axis=0)
    return arr.mean(axis=0), arr.std(axis=0, ddof=1)

# Export summary CSV (20 groups x key metrics)
summary_rows = []
for i, g in enumerate(groups):
    row = {"group": int(g), "task_range": f"{(g-1)*50+1}-{g*50}"}
    for col in ["train_acc", "test_acc", "ftleA_mean", "ftleA_mean_within", "ftleA_mean_boundary",
                "ftleB_mean", "ftleC_same_mean", "ftleC_diff_mean", "sat_frac", "eff_rank", "weight_norm"]:
        m, s = mean_std(ni_grp, col)
        row[f"nointv_{col}_mean"] = round(float(m[i]), 5)
        row[f"nointv_{col}_std"] = round(float(s[i]), 5)
    for col in ["train_acc", "test_acc", "ftleA_mean"]:
        m, s = mean_std(ri_grp, col)
        row[f"reinit_{col}_mean"] = round(float(m[i]), 5)
        row[f"reinit_{col}_std"] = round(float(s[i]), 5)
    summary_rows.append(row)
pd.DataFrame(summary_rows).to_csv(OUT_DIR / "数据_阶段1_汇总_2026-11-26.csv", index=False)

# Compute pass/fail statistics
last100_train = [df[df["task"] > 900]["train_acc"].mean() for df in nointv_dfs]
last100_test = [df[df["task"] > 900]["test_acc"].mean() for df in nointv_dfs]
last100_gap = [abs(a - b) for a, b in zip(last100_train, last100_test)]
first50_ftle = [df[df["task"] <= 50]["ftleA_mean"].mean() for df in nointv_dfs]
last100_ftle = [df[df["task"] > 900]["ftleA_mean"].mean() for df in nointv_dfs]
last100_within = [df[df["task"] > 900]["ftleA_mean_within"].mean() for df in nointv_dfs]
last100_boundary = [df[df["task"] > 900]["ftleA_mean_boundary"].mean() for df in nointv_dfs]
first50_within = [df[df["task"] <= 50]["ftleA_mean_within"].mean() for df in nointv_dfs]
first50_boundary = [df[df["task"] <= 50]["ftleA_mean_boundary"].mean() for df in nointv_dfs]
spearman_seeds = [float(spearmanr(df["task"], df["ftleA_mean"]).statistic) for df in nointv_dfs]
mean_ftle_curve = np.mean([df["ftleA_mean"].values for df in nointv_dfs], axis=0)
spearman_mean_curve = float(spearmanr(nointv_dfs[0]["task"].values, mean_ftle_curve).statistic)

ri_min_train = min(df["train_acc"].min() for df in reinit_dfs)
ri_min_test = min(df["test_acc"].min() for df in reinit_dfs)
ri_mean_test = [df["test_acc"].mean() for df in reinit_dfs]
ri_mean_ftle = [df["ftleA_mean"].mean() for df in reinit_dfs]

first50_sat = [df[df["task"] <= 50]["sat_frac"].mean() for df in nointv_dfs]
last100_sat = [df[df["task"] > 900]["sat_frac"].mean() for df in nointv_dfs]
first50_rank = [df[df["task"] <= 50]["eff_rank"].mean() for df in nointv_dfs]
last100_rank = [df[df["task"] > 900]["eff_rank"].mean() for df in nointv_dfs]
first50_wnorm = [df[df["task"] <= 50]["weight_norm"].mean() for df in nointv_dfs]
last100_wnorm = [df[df["task"] > 900]["weight_norm"].mean() for df in nointv_dfs]
spearman_sat_ftle = [float(spearmanr(df["sat_frac"], df["ftleA_mean"]).statistic) for df in nointv_dfs]

def fmt_ms(vals):
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "per_seed": [float(v) for v in vals]}

stats = {
    "last100_train_acc": fmt_ms(last100_train),
    "last100_test_acc": fmt_ms(last100_test),
    "last100_acc_gap": fmt_ms(last100_gap),
    "first50_ftleA": fmt_ms(first50_ftle),
    "last100_ftleA": fmt_ms(last100_ftle),
    "first50_within": fmt_ms(first50_within),
    "last100_within": fmt_ms(last100_within),
    "first50_boundary": fmt_ms(first50_boundary),
    "last100_boundary": fmt_ms(last100_boundary),
    "spearman_ftleA_task_per_seed": fmt_ms(spearman_seeds),
    "spearman_ftleA_task_mean_curve": spearman_mean_curve,
    "reinit_min_train_acc": float(ri_min_train),
    "reinit_min_test_acc": float(ri_min_test),
    "reinit_mean_test_acc": fmt_ms(ri_mean_test),
    "reinit_mean_ftleA": fmt_ms(ri_mean_ftle),
    "first50_sat_frac": fmt_ms(first50_sat),
    "last100_sat_frac": fmt_ms(last100_sat),
    "first50_eff_rank": fmt_ms(first50_rank),
    "last100_eff_rank": fmt_ms(last100_rank),
    "first50_weight_norm": fmt_ms(first50_wnorm),
    "last100_weight_norm": fmt_ms(last100_wnorm),
    "spearman_sat_vs_ftleA": fmt_ms(spearman_sat_ftle),
    "wall_time_nointv_sec": [float(df["wall_time"].iloc[-1]) for df in nointv_dfs],
    "wall_time_reinit_sec": [float(df["wall_time"].iloc[-1]) for df in reinit_dfs],
}

# --- Fig 1: Accuracy ---
fig, ax = plt.subplots(figsize=(5.5, 3.4))
m_tr, s_tr = mean_std(ni_grp, "train_acc")
m_te, s_te = mean_std(ni_grp, "test_acc")
rm_te, rs_te = mean_std(ri_grp, "test_acc")
ax.plot(groups, m_tr, color=PRIMARY, lw=1.6, marker="o", ms=3, label="No Intv. 训练准确率")
ax.fill_between(groups, m_tr - s_tr, m_tr + s_tr, color=PRIMARY, alpha=0.15)
ax.plot(groups, m_te, color=CONTRAST, lw=1.6, ls="-.", marker="s", ms=3, label="No Intv. 测试准确率")
ax.fill_between(groups, m_te - s_te, m_te + s_te, color=CONTRAST, alpha=0.15)
ax.plot(groups, rm_te, color=GRAY, lw=1.4, ls="--", marker="^", ms=3, label="Reinit 测试准确率")
ax.fill_between(groups, rm_te - rs_te, rm_te + rs_te, color=GRAY, alpha=0.15)
ax.axhline(0.7, color=CONTRAST, ls=":", lw=1.0, alpha=0.8)
ax.text(1.2, 0.71, "Type-1 判据上限 (0.70)", color=CONTRAST, fontsize=8)
ax.axhline(0.9, color=GRAY, ls=":", lw=1.0, alpha=0.8)
ax.text(1.2, 0.875, "Reinit 判据下限 (0.90)", color=GRAY, fontsize=8)
ax.annotate(f"末段测试 {m_te[-1]:.3f}", xy=(20, m_te[-1]), xytext=(14.5, 0.93),
            arrowprops=dict(arrowstyle="->", color=CONTRAST, lw=0.8), fontsize=8, color=CONTRAST)
ax.set_xlabel("任务组（每组 50 个任务）")
ax.set_ylabel("准确率")
ax.set_xlim(1, 20.5)
ax.set_ylim(0.45, 1.02)
ax.legend(frameon=False, loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "s1_fig1_准确率.png")
plt.close(fig)

# --- Fig 2: FTLE distribution ---
fig, ax = plt.subplots(figsize=(5.5, 3.4))
task_list = [1, 250, 500, 1000]
colors = [GRAY, "#5ca4b8", PRIMARY, CONTRAST]
bins = np.linspace(-15, 6, 70)
ftle_dist_stats = {}
for t, c in zip(task_list, colors):
    vals = np.concatenate([np.load(SCRATCH / f"s1_nointv_seed{s}" / f"ftle_task{t}.npz")["pre_A"] for s in seeds])
    vals = vals[np.isfinite(vals)]
    ftle_dist_stats[t] = {"mean": float(vals.mean()), "median": float(np.median(vals)), "p5": float(np.percentile(vals, 5)), "p95": float(np.percentile(vals, 95))}
    ax.hist(vals, bins=bins, density=True, histtype="stepfilled", alpha=0.22, color=c)
    ax.hist(vals, bins=bins, density=True, histtype="step", lw=1.5, color=c, label=f"任务 {t}（均值 {vals.mean():.2f}）")
ax.axvline(0, color="#444444", ls=":", lw=1.0)
ax.set_xlabel("训练前 FTLE-A")
ax.set_ylabel("概率密度")
ax.legend(frameon=False, loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "s1_fig2_FTLE分布.png")
plt.close(fig)
stats["ftle_dist_pooled"] = ftle_dist_stats

# --- Fig 3: Mean FTLE overall vs within vs boundary ---
fig, ax = plt.subplots(figsize=(5.5, 3.4))
for col, label, color, ls, mk in [
    ("ftleA_mean", "总体 FTLE-A", PRIMARY, "-", "o"),
    ("ftleA_mean_within", "类内样本（最远 50%）", CONTRAST, "--", "s"),
    ("ftleA_mean_boundary", "近边界样本（最近 20%）", ACCENT, "-.", "^"),
]:
    m, s = mean_std(ni_grp, col)
    ax.plot(groups, m, color=color, lw=1.5, ls=ls, marker=mk, ms=3, label=label)
    ax.fill_between(groups, m - s, m + s, color=color, alpha=0.14)
rm_f, rs_f = mean_std(ri_grp, "ftleA_mean")
ax.plot(groups, rm_f, color=GRAY, lw=1.2, ls=":", label="Reinit 总体 FTLE-A")
ax.axhline(0, color="#444444", ls=":", lw=0.8)
ax.set_xlabel("任务组（每组 50 个任务）")
ax.set_ylabel("训练前平均 FTLE-A")
ax.legend(frameon=False, loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "s1_fig3_FTLE均值_类内vs边界.png")
plt.close(fig)

# --- Fig 4: Other indicators (3 panels) ---
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1))
# (a) sat_frac + FTLE-A on twin axis
ax = axes[0]
m_sat, s_sat = mean_std(ni_grp, "sat_frac")
m_ft, s_ft = mean_std(ni_grp, "ftleA_mean")
l1, = ax.plot(groups, m_sat * 100, color=PRIMARY, lw=1.5, marker="o", ms=2.5, label="饱和比例 (%)")
ax.fill_between(groups, (m_sat - s_sat) * 100, (m_sat + s_sat) * 100, color=PRIMARY, alpha=0.15)
ax.set_xlabel("任务组（每组 50 个任务）")
ax.set_ylabel("tanh 饱和比例 (%)", color=PRIMARY)
ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
l2, = ax2.plot(groups, m_ft, color=CONTRAST, lw=1.4, ls="--", label="FTLE-A 均值")
ax2.set_ylabel("FTLE-A 均值", color=CONTRAST)
ax.legend([l1, l2], ["饱和比例 (%)", "FTLE-A 均值"], frameon=False, loc="upper left", fontsize=7.5)
ax.text(-0.18, 1.05, "(a)", transform=ax.transAxes, fontweight="bold")

# (b) eff_rank
ax = axes[1]
m_rk, s_rk = mean_std(ni_grp, "eff_rank")
ax.plot(groups, m_rk, color=PRIMARY, lw=1.5, marker="s", ms=2.5)
ax.fill_between(groups, m_rk - s_rk, m_rk + s_rk, color=PRIMARY, alpha=0.15)
ax.set_xlabel("任务组（每组 50 个任务）")
ax.set_ylabel("表征有效秩")
ax.text(-0.18, 1.05, "(b)", transform=ax.transAxes, fontweight="bold")

# (c) weight_norm
ax = axes[2]
m_wn, s_wn = mean_std(ni_grp, "weight_norm")
ax.plot(groups, m_wn, color=PRIMARY, lw=1.5, marker="^", ms=2.5)
ax.fill_between(groups, m_wn - s_wn, m_wn + s_wn, color=PRIMARY, alpha=0.15)
ax.set_xlabel("任务组（每组 50 个任务）")
ax.set_ylabel("权重 L2 范数")
ax.text(-0.18, 1.05, "(c)", transform=ax.transAxes, fontweight="bold")

fig.tight_layout()
fig.savefig(FIG_DIR / "s1_fig4_其他指标.png")
plt.close(fig)

# --- Fig 5: Representation PCA (seed 0, tasks 1, 500, 1000) ---
fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2))
pca_info = {}
for ax, t, tag in zip(axes, [1, 500, 1000], ["(a)", "(b)", "(c)"]):
    z = np.load(SCRATCH / "s1_nointv_seed0" / f"repr_task{t}.npz")
    h, y = z["h"], z["y"]
    hc = h - h.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(hc, full_matrices=False)
    proj = hc @ Vt[:2].T
    var_ratio = (S ** 2) / (S ** 2).sum()
    pca_info[t] = {"pc1_var": float(var_ratio[0]), "pc2_var": float(var_ratio[1]), "total_std": float(np.sqrt((hc ** 2).sum(axis=1).mean()))}
    idx = np.arange(0, len(y), 4)  # subsample 2551 pts for crisp scatter
    for cls, col, lbl in [(0, PRIMARY, "类 0"), (1, CONTRAST, "类 1")]:
        m = y[idx] == cls
        ax.scatter(proj[idx][m, 0], proj[idx][m, 1], s=3, alpha=0.35, color=col, edgecolors="none", label=lbl)
    ax.set_xlabel(f"PC1 ({var_ratio[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({var_ratio[1]*100:.1f}%)")
    ax.text(0.03, 0.93, f"{tag} 任务 {t}", transform=ax.transAxes, fontweight="bold", fontsize=8.5)
    if t == 1:
        ax.legend(frameon=False, markerscale=2.5, loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "s1_fig5_表征坍缩示意.png")
plt.close(fig)
stats["pca_seed0"] = pca_info

print(json.dumps(stats, indent=2, ensure_ascii=False))
