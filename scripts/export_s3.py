import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BRAIN = Path("/Users/jinpinggenius/.gemini/antigravity/brain/1bd069d8-b3e0-464c-a3c1-8d943ec7d5cf/scratch")
S3_DIR = BRAIN / "export_s3"
S1B_DIR = BRAIN / "export_s1b"
S2_DIR = BRAIN / "export_s2_s5"
OUT_DIR = Path("/Users/jinpinggenius/Library/Mobile Documents/iCloud~md~obsidian/Documents/AI_research_Vault/04_Projects/实验/06_可持续性学习_LoP双类型复现/阶段3")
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
PURPLE = "#6b4c9a"

seeds = [0, 1, 2]

def get_dir(task_type, w, s):
    if task_type == "s1" and w == 10:
        return S1B_DIR / f"s1b_formal_nointv_seed{s}"
    if task_type == "s2" and w == 300:
        return S2_DIR / f"s2_nointv_seed{s}"
    return S3_DIR / f"s3_{task_type}_w{w}_seed{s}"

summary_rows = []
stats_out = {"s1": {}, "s2": {}}

for task_type, widths, tail_n, final_t in [("s1", [10, 30, 100], 100, 1000), ("s2", [10, 30, 100, 300], 40, 200)]:
    for w in widths:
        trs, tes, ftles, ranks, sats, wnorms = [], [], [], [], [], []
        for s in seeds:
            df = pd.read_csv(get_dir(task_type, w, s) / "metrics.csv")
            tail = df.tail(tail_n)
            trs.append(float(tail["train_acc"].mean()))
            tes.append(float(tail["test_acc"].mean()))
            ftles.append(float(tail["ftleA_mean"].mean()))
            ranks.append(float(tail["eff_rank"].mean()))
            sats.append(float(tail["sat_frac"].mean()))
            wnorms.append(float(tail["weight_norm"].mean()))
        rec = {
            "task_type": task_type, "width": w, "n_seeds": 3,
            "train_acc_mean": round(float(np.mean(trs)), 4), "train_acc_std": round(float(np.std(trs, ddof=1)), 4),
            "test_acc_mean": round(float(np.mean(tes)), 4), "test_acc_std": round(float(np.std(tes, ddof=1)), 4),
            "ftleA_mean": round(float(np.mean(ftles)), 3), "ftleA_std": round(float(np.std(ftles, ddof=1)), 3),
            "eff_rank_mean": round(float(np.mean(ranks)), 2), "eff_rank_std": round(float(np.std(ranks, ddof=1)), 2),
            "sat_frac_mean": round(float(np.mean(sats)), 4), "weight_norm_mean": round(float(np.mean(wnorms)), 2),
            "per_seed_test": [round(v, 4) for v in tes],
            "per_seed_ftleA": [round(v, 2) for v in ftles],
        }
        summary_rows.append({k: v for k, v in rec.items() if not isinstance(v, list)})
        stats_out[task_type][w] = rec

pd.DataFrame(summary_rows).to_csv(OUT_DIR / "数据_阶段3_宽度扫描_2026-11-29.csv", index=False)

# --- Fig 1: Phase diagram (2 panels) ---
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
for ax, task_type, widths, tag, title_lbl in [
    (axes[0], "s1", [10, 30, 100], "(a)", "2D XOR（1000 任务，末 100 任务均值）"),
    (axes[1], "s2", [10, 30, 100, 300], "(b)", "30D 超平面（200 任务，末 40 任务均值）"),
]:
    x = np.arange(len(widths))
    tr_m = [stats_out[task_type][w]["train_acc_mean"] for w in widths]
    tr_s = [stats_out[task_type][w]["train_acc_std"] for w in widths]
    te_m = [stats_out[task_type][w]["test_acc_mean"] for w in widths]
    te_s = [stats_out[task_type][w]["test_acc_std"] for w in widths]
    ft_m = [stats_out[task_type][w]["ftleA_mean"] for w in widths]
    ft_s = [stats_out[task_type][w]["ftleA_std"] for w in widths]

    l1 = ax.errorbar(x, tr_m, yerr=tr_s, color=PRIMARY, lw=1.6, marker="o", ms=5, capsize=3, label="训练准确率")
    l2 = ax.errorbar(x, te_m, yerr=te_s, color=CONTRAST, lw=1.6, ls="-.", marker="s", ms=5, capsize=3, label="测试准确率")
    ax.set_xticks(x)
    ax.set_xticklabels([str(w) for w in widths])
    ax.set_xlabel(f"隐藏层宽度 — {title_lbl}")
    ax.set_ylabel("准确率")
    ax.set_ylim(0.42, 1.06)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.errorbar(x, ft_m, yerr=ft_s, color=ACCENT, lw=1.5, ls="--", marker="^", ms=5, capsize=3, label="训练前 FTLE-A")
    ax2.axhline(0, color=GRAY, ls=":", lw=0.9)
    ax2.set_ylabel("训练前平均 FTLE-A", color=ACCENT)
    ax.text(-0.14, 1.05, tag, transform=ax.transAxes, fontweight="bold")
    if task_type == "s1":
        ax.text(0.52, 0.06, "注：w=300 任务 1 梯度爆炸 (NaN)", transform=ax.transAxes, fontsize=7.5, color=GRAY)
        ax.legend([l1, l2, l3], ["训练准确率", "测试准确率", "FTLE-A（右轴）"], frameon=False, loc="center right", fontsize=7.5)
    else:
        ax.annotate("临界双态\n(1 seed −8, 2 seeds +4)", xy=(1, te_m[1]), xytext=(0.45, 0.78),
                    arrowprops=dict(arrowstyle="->", color=CONTRAST, lw=0.8), fontsize=7.5, color=CONTRAST)
fig.tight_layout()
fig.savefig(FIG_DIR / "s3_fig1_相图.png")
plt.close(fig)

# --- Fig 2: Final FTLE distribution by width (2 panels) ---
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
w_colors = {10: CONTRAST, 30: PURPLE, 100: PRIMARY, 300: ACCENT}

for ax, task_type, widths, final_t, xlim, tag in [
    (axes[0], "s1", [10, 30, 100], 1000, (-55, 6), "(a)"),
    (axes[1], "s2", [10, 30, 100, 300], 200, (-14, 8), "(b)"),
]:
    bins = np.linspace(xlim[0], xlim[1], 70)
    for w in widths:
        vals = np.concatenate([np.load(get_dir(task_type, w, s) / f"ftle_task{final_t}.npz")["pre_A"] for s in seeds])
        vals = vals[np.isfinite(vals)]
        ax.hist(vals, bins=bins, density=True, histtype="stepfilled", alpha=0.20, color=w_colors[w])
        ax.hist(vals, bins=bins, density=True, histtype="step", lw=1.5, color=w_colors[w],
                label=f"w={w}（均值 {vals.mean():.1f}）")
    ax.axvline(0, color="#444444", ls=":", lw=1.0)
    ax.set_xlabel(f"最终任务（任务 {final_t}）训练前 FTLE-A")
    ax.set_ylabel("概率密度")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.text(-0.14, 1.05, tag, transform=ax.transAxes, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG_DIR / "s3_fig2_FTLE分布_按宽度.png")
plt.close(fig)

print(json.dumps(stats_out, indent=2, ensure_ascii=False))
