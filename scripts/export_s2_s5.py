import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRATCH = Path("/Users/jinpinggenius/.gemini/antigravity/brain/1bd069d8-b3e0-464c-a3c1-8d943ec7d5cf/scratch/export_s2_s5")
PROJ = Path("/Users/jinpinggenius/Library/Mobile Documents/iCloud~md~obsidian/Documents/AI_research_Vault/04_Projects/实验/06_可持续性学习_LoP双类型复现")
S2_DIR = PROJ / "阶段2"
S5_DIR = PROJ / "阶段5"
(S2_DIR / "figures").mkdir(parents=True, exist_ok=True)
(S5_DIR / "figures").mkdir(parents=True, exist_ok=True)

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

# ==================== STAGE 2 ====================
seeds = [0, 1, 2, 3, 4]
ni_dfs = [pd.read_csv(SCRATCH / f"s2_nointv_seed{s}" / "metrics.csv") for s in seeds]
ri_dfs = [pd.read_csv(SCRATCH / f"s2_reinit_seed{s}" / "metrics.csv") for s in seeds]

tasks = ni_dfs[0]["task"].values
ri_tasks = ri_dfs[0]["task"].values

def ms(dfs, col):
    arr = np.stack([d[col].values for d in dfs], axis=0)
    return arr.mean(axis=0), arr.std(axis=0, ddof=1)

# Export S2 summary CSV
s2_rows = []
for i, t in enumerate(tasks):
    r = {"task": int(t)}
    for col in ["train_acc", "test_acc", "ftleA_mean", "ftleA_mean_within", "ftleA_mean_boundary",
                "ftleB_mean", "ftleC_same_mean", "ftleC_diff_mean", "sat_frac", "eff_rank", "weight_norm",
                "post_ftleA_mean", "post_trainsub_ftleA_mean"]:
        m, s = ms(ni_dfs, col)
        r[f"nointv_{col}_mean"] = round(float(m[i]), 5)
        r[f"nointv_{col}_std"] = round(float(s[i]), 5)
    s2_rows.append(r)
pd.DataFrame(s2_rows).to_csv(S2_DIR / "数据_阶段2_汇总_2026-11-27.csv", index=False)

# Stage 2 stats
def fmt(vals):
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "per_seed": [float(v) for v in vals]}

first10_te = [df[df["task"] <= 10]["test_acc"].mean() for df in ni_dfs]
last40_tr = [df[df["task"] > 160]["train_acc"].mean() for df in ni_dfs]
last40_te = [df[df["task"] > 160]["test_acc"].mean() for df in ni_dfs]
te_drop = [a - b for a, b in zip(first10_te, last40_te)]
sp_seeds = [float(spearmanr(df["task"], df["ftleA_mean"]).statistic) for df in ni_dfs]
sp_mean = float(spearmanr(tasks, np.mean([df["ftleA_mean"].values for df in ni_dfs], axis=0)).statistic)

s2_stats = {
    "first10_test_acc": fmt(first10_te),
    "last40_train_acc": fmt(last40_tr),
    "last40_test_acc": fmt(last40_te),
    "test_acc_drop": fmt(te_drop),
    "spearman_ftleA_per_seed": fmt(sp_seeds),
    "spearman_ftleA_mean_curve": sp_mean,
    "task1_ftleA": fmt([df.iloc[0]["ftleA_mean"] for df in ni_dfs]),
    "last40_ftleA": fmt([df[df["task"] > 160]["ftleA_mean"].mean() for df in ni_dfs]),
    "first10_within": fmt([df[df["task"] <= 10]["ftleA_mean_within"].mean() for df in ni_dfs]),
    "last40_within": fmt([df[df["task"] > 160]["ftleA_mean_within"].mean() for df in ni_dfs]),
    "first10_boundary": fmt([df[df["task"] <= 10]["ftleA_mean_boundary"].mean() for df in ni_dfs]),
    "last40_boundary": fmt([df[df["task"] > 160]["ftleA_mean_boundary"].mean() for df in ni_dfs]),
    "last40_post_test_ftleA": fmt([df[df["task"] > 160]["post_ftleA_mean"].mean() for df in ni_dfs]),
    "last40_post_train_ftleA": fmt([df[df["task"] > 160]["post_trainsub_ftleA_mean"].mean() for df in ni_dfs]),
    "first10_sat": fmt([df[df["task"] <= 10]["sat_frac"].mean() for df in ni_dfs]),
    "last40_sat": fmt([df[df["task"] > 160]["sat_frac"].mean() for df in ni_dfs]),
    "first10_rank": fmt([df[df["task"] <= 10]["eff_rank"].mean() for df in ni_dfs]),
    "last40_rank": fmt([df[df["task"] > 160]["eff_rank"].mean() for df in ni_dfs]),
    "first10_wnorm": fmt([df[df["task"] <= 10]["weight_norm"].mean() for df in ni_dfs]),
    "last40_wnorm": fmt([df[df["task"] > 160]["weight_norm"].mean() for df in ni_dfs]),
    "reinit_mean_test_acc": fmt([df["test_acc"].mean() for df in ri_dfs]),
    "reinit_mean_ftleA": fmt([df["ftleA_mean"].mean() for df in ri_dfs]),
    "wall_time_nointv_sec": [float(df["wall_time"].iloc[-1]) for df in ni_dfs],
    "wall_time_reinit_sec": [float(df["wall_time"].iloc[-1]) for df in ri_dfs],
}

# s2_fig1: Accuracy
fig, ax = plt.subplots(figsize=(5.6, 3.4))
m_tr, s_tr = ms(ni_dfs, "train_acc")
m_te, s_te = ms(ni_dfs, "test_acc")
rm_te, rs_te = ms(ri_dfs, "test_acc")
ax.plot(tasks, m_tr, color=PRIMARY, lw=1.6, label="No Intv. 训练准确率")
ax.fill_between(tasks, m_tr - s_tr, m_tr + s_tr, color=PRIMARY, alpha=0.15)
ax.plot(tasks, m_te, color=CONTRAST, lw=1.6, ls="-.", label="No Intv. 测试准确率")
ax.fill_between(tasks, m_te - s_te, m_te + s_te, color=CONTRAST, alpha=0.15)
ax.plot(ri_tasks, rm_te, color=GRAY, lw=1.4, ls="--", marker="^", ms=3, label="Reinit 测试准确率")
ax.fill_between(ri_tasks, rm_te - rs_te, rm_te + rs_te, color=GRAY, alpha=0.15)
ax.axhline(0.95, color=PRIMARY, ls=":", lw=0.9, alpha=0.7)
ax.text(5, 0.93, "训练保持判据 (0.95)", color=PRIMARY, fontsize=7.5)
ax.annotate(f"末 20% 测试 {np.mean(last40_te):.3f}\n(较前 10 任务降 {np.mean(te_drop):.3f})",
            xy=(190, m_te[189]), xytext=(105, 0.67),
            arrowprops=dict(arrowstyle="->", color=CONTRAST, lw=0.8), fontsize=8, color=CONTRAST)
ax.set_xlabel("任务序号")
ax.set_ylabel("准确率")
ax.set_xlim(1, 202)
ax.set_ylim(0.50, 1.03)
ax.legend(frameon=False, loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(S2_DIR / "figures" / "s2_fig1_准确率.png")
plt.close(fig)

# s2_fig2: FTLE distribution (Tasks 1, 100, 200)
fig, ax = plt.subplots(figsize=(5.6, 3.4))
bins = np.linspace(0.5, 6.5, 65)
dist_s2 = {}
for t, c in [(1, GRAY), (100, PRIMARY), (200, CONTRAST)]:
    vals = np.concatenate([np.load(SCRATCH / f"s2_nointv_seed{s}" / f"ftle_task{t}.npz")["pre_A"] for s in seeds])
    vals = vals[np.isfinite(vals)]
    dist_s2[t] = {"mean": float(vals.mean()), "p5": float(np.percentile(vals, 5)), "p95": float(np.percentile(vals, 95))}
    ax.hist(vals, bins=bins, density=True, histtype="stepfilled", alpha=0.25, color=c)
    ax.hist(vals, bins=bins, density=True, histtype="step", lw=1.5, color=c, label=f"任务 {t}（均值 {vals.mean():.2f}）")
ax.set_xlabel("训练前 FTLE-A")
ax.set_ylabel("概率密度")
ax.legend(frameon=False, loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig(S2_DIR / "figures" / "s2_fig2_FTLE分布.png")
plt.close(fig)
s2_stats["ftle_dist_pooled"] = dist_s2

# s2_fig3: Mean FTLE overall vs within vs boundary
fig, ax = plt.subplots(figsize=(5.6, 3.4))
for col, lbl, c, ls in [
    ("ftleA_mean", "总体 FTLE-A", PRIMARY, "-"),
    ("ftleA_mean_boundary", "近边界样本（最近 20%）", CONTRAST, "-."),
    ("ftleA_mean_within", "类内样本（最远 50%）", ACCENT, "--"),
]:
    m, s = ms(ni_dfs, col)
    ax.plot(tasks, m, color=c, lw=1.5, ls=ls, label=lbl)
    ax.fill_between(tasks, m - s, m + s, color=c, alpha=0.14)
rm_f, rs_f = ms(ri_dfs, "ftleA_mean")
ax.plot(ri_tasks, rm_f, color=GRAY, lw=1.3, ls=":", marker="o", ms=2.5, label="Reinit 总体 FTLE-A")
ax.set_xlabel("任务序号")
ax.set_ylabel("训练前平均 FTLE-A")
ax.legend(frameon=False, loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(S2_DIR / "figures" / "s2_fig3_FTLE均值_类内vs边界.png")
plt.close(fig)

# s2_fig4: Other indicators (3 panels)
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1))
ax = axes[0]
m_sat, s_sat = ms(ni_dfs, "sat_frac")
m_ft, _ = ms(ni_dfs, "ftleA_mean")
l1, = ax.plot(tasks, m_sat * 100, color=PRIMARY, lw=1.5, label="饱和比例 (%)")
ax.fill_between(tasks, (m_sat - s_sat) * 100, (m_sat + s_sat) * 100, color=PRIMARY, alpha=0.15)
ax.set_xlabel("任务序号"); ax.set_ylabel("tanh 饱和比例 (%)", color=PRIMARY)
ax2 = ax.twinx(); ax2.spines["top"].set_visible(False)
l2, = ax2.plot(tasks, m_ft, color=CONTRAST, lw=1.4, ls="--", label="FTLE-A 均值")
ax2.set_ylabel("FTLE-A 均值", color=CONTRAST)
ax.legend([l1, l2], ["饱和比例 (%)", "FTLE-A 均值"], frameon=False, loc="upper left", fontsize=7.5)
ax.text(-0.18, 1.05, "(a)", transform=ax.transAxes, fontweight="bold")

ax = axes[1]
m_rk, s_rk = ms(ni_dfs, "eff_rank")
ax.plot(tasks, m_rk, color=PRIMARY, lw=1.5)
ax.fill_between(tasks, m_rk - s_rk, m_rk + s_rk, color=PRIMARY, alpha=0.15)
ax.set_xlabel("任务序号"); ax.set_ylabel("表征有效秩")
ax.text(-0.18, 1.05, "(b)", transform=ax.transAxes, fontweight="bold")

ax = axes[2]
m_wn, s_wn = ms(ni_dfs, "weight_norm")
ax.plot(tasks, m_wn, color=PRIMARY, lw=1.5)
ax.fill_between(tasks, m_wn - s_wn, m_wn + s_wn, color=PRIMARY, alpha=0.15)
ax.set_xlabel("任务序号"); ax.set_ylabel("权重 L2 范数")
ax.text(-0.18, 1.05, "(c)", transform=ax.transAxes, fontweight="bold")
fig.tight_layout()
fig.savefig(S2_DIR / "figures" / "s2_fig4_其他指标.png")
plt.close(fig)

# s2_fig5: Chaos along a line crossing boundaries (seed 0, task 1 vs task 200)
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=True)
line_info = {}
for ax, t, tag, col in [(axes[0], 1, "(a)", PRIMARY), (axes[1], 200, "(b)", CONTRAST)]:
    z = np.load(SCRATCH / "s2_nointv_seed0" / f"line_task{t}.npz")
    s_coord = z["s"]
    margin = z["output"][:, 0] - z["output"][:, 1]
    proj0 = float(z["proj0"])
    ths = z["thresholds"]
    ax.plot(s_coord, margin, color=col, lw=1.1)
    ax.axhline(0, color=GRAY, ls=":", lw=0.8)
    for th in ths:
        s_b = float(th - proj0)
        if -0.5 <= s_b <= 0.5:
            ax.axvline(s_b, color="#555555", ls="--", lw=0.8, alpha=0.6)
    tv = float(np.abs(np.diff(margin)).sum())
    sign_flips = int(np.sum(np.diff(np.sign(margin)) != 0))
    line_info[t] = {"total_variation": tv, "sign_flips": sign_flips}
    ax.set_xlabel("沿法向量位移 s")
    ax.text(0.03, 0.92, f"{tag} 任务 {t}（总变差 {tv:.1f}，过零 {sign_flips} 次）", transform=ax.transAxes, fontweight="bold", fontsize=8.5)
axes[0].set_ylabel("输出差值 $y_0 - y_1$")
fig.tight_layout()
fig.savefig(S2_DIR / "figures" / "s2_fig5_边界混沌剖面.png")
plt.close(fig)
s2_stats["line_chaos_seed0"] = line_info

# ==================== STAGE 5 CIFAR-100 ====================
methods = [
    ("nointv", "No Intv.", GRAY, "--", "o"),
    ("reinit", "Reinit", ACCENT, "-.", "^"),
    ("gmixup", "G-Mixup", PRIMARY, "-", "s"),
    ("reinit_gmixup", "Reinit + G-Mixup", CONTRAST, ":", "D"),
]
c100_dfs = {k: pd.read_csv(SCRATCH / f"s5_c100_025x_{k}_s0" / "metrics.csv") for k, *_ in methods}

# Save combined CSV
comb = pd.DataFrame({"task": c100_dfs["nointv"]["task"], "n_classes": c100_dfs["nointv"]["n_classes"]})
for k, *_ in methods:
    for col in ["train_acc", "test_acc", "ftleA_mean", "eff_rank", "weight_norm"]:
        comb[f"{k}_{col}"] = c100_dfs[k][col].round(5)
comb.to_csv(S5_DIR / "数据_阶段5_CIFAR100_025x_seed0_2026-11-27.csv", index=False)

# 4-task block averages matching Paper Table 3 (0-1: tasks 1-4, ..., 4-5: tasks 17-20)
blocks = [(1, 4), (5, 8), (9, 12), (13, 16), (17, 20)]
c100_table3 = {}
for k, *_ in methods:
    df = c100_dfs[k]
    c100_table3[k] = {
        f"{a}-{b}": float(df[(df["task"] >= a) & (df["task"] <= b)]["test_acc"].mean())
        for a, b in blocks
    }
    c100_table3[k]["final_t20_test"] = float(df.iloc[-1]["test_acc"])
    c100_table3[k]["final_t20_train"] = float(df.iloc[-1]["train_acc"])
    c100_table3[k]["final_t20_ftleA"] = float(df.iloc[-1]["ftleA_mean"])
    c100_table3[k]["wall_time_sec"] = float(df.iloc[-1]["wall_time"])

# s5_fig1: CIFAR-100 test acc curves + Paper Table 3 reference points
fig, ax = plt.subplots(figsize=(6.0, 3.6))
for k, lbl, c, ls, mk in methods:
    df = c100_dfs[k]
    ax.plot(df["task"], df["test_acc"], color=c, lw=1.6, ls=ls, marker=mk, ms=3.5, label=lbl)
# Paper Table 3 block centers (2.5, 6.5, 10.5, 14.5, 18.5)
paper_x = [2.5, 6.5, 10.5, 14.5, 18.5]
paper_ni = [0.927, 0.812, 0.754, 0.708, 0.661]
paper_gm = [0.932, 0.825, 0.772, 0.732, 0.697]
ax.scatter(paper_x, paper_ni, color=GRAY, marker="x", s=38, lw=1.3, zorder=5, label="论文表3 No Intv.")
ax.scatter(paper_x, paper_gm, color=PRIMARY, marker="+", s=50, lw=1.5, zorder=5, label="论文表3 G-Mixup")
ax.set_xlabel("增量任务序号（每任务 +5 类，任务 20 = 100 类）")
ax.set_ylabel("测试准确率（全部已学类）")
ax.set_xlim(0.5, 20.5)
ax.set_ylim(0.62, 0.98)
ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=7.5)
fig.tight_layout()
fig.savefig(S5_DIR / "figures" / "s5_fig1_CIFAR100准确率曲线.png")
plt.close(fig)

# s5_fig2: FTLE, eff_rank, weight_norm (3 panels)
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
for ax, col, ylabel, tag in [
    (axes[0], "ftleA_mean", "FTLE-A（幂迭代）", "(a)"),
    (axes[1], "eff_rank", "表征有效秩", "(b)"),
    (axes[2], "weight_norm", "权重 L2 范数", "(c)"),
]:
    for k, lbl, c, ls, mk in methods:
        df = c100_dfs[k]
        ax.plot(df["task"], df[col], color=c, lw=1.4, ls=ls, marker=mk, ms=2.8, label=lbl)
    ax.set_xlabel("任务序号")
    ax.set_ylabel(ylabel)
    ax.text(-0.18, 1.05, tag, transform=ax.transAxes, fontweight="bold")
axes[0].legend(frameon=False, loc="lower right", fontsize=7.5)
fig.tight_layout()
fig.savefig(S5_DIR / "figures" / "s5_fig2_CIFAR100_FTLE.png")
plt.close(fig)

print(json.dumps({"stage2": s2_stats, "stage5_c100": c100_table3}, indent=2, ensure_ascii=False))
