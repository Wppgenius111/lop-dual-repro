"""Write the morning report from run directories; reads only, never edits run data."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
JOBS = [(f"s1_nointv_seed{s}", 1000) for s in range(5)] + [(f"s1_reinit_seed{s}", 100) for s in range(5)]
lines, counts = [], {"成功": 0, "重试后成功": 0, "跳过": 0, "待判断": 0}
for name, expected in JOBS:
    run, status = ROOT / "runs" / name, ROOT / "queue" / "status"
    rows, note = 0, ""
    bad = False
    if (run / "metrics.csv").exists():
        df = pd.read_csv(run / "metrics.csv")
        rows = len(df)
        cols = ["train_acc", "test_acc", "last_batch_loss", "ftleA_mean", "post_ftleA_mean"]
        bad = not np.isfinite(df[cols].to_numpy()).all() or df.ftleA_nonfinite_frac.max() > 0 or df.post_ftleA_nonfinite_frac.max() > 0
        tail = df.tail(max(1, min(100, rows // 10)))
        note = f"末段训练 {tail.train_acc.mean():.3f}，测试 {tail.test_acc.mean():.3f}，训练前 FTLE-A {tail.ftleA_mean.mean():.2f}"
    if (status / f"{name}.ok").exists() and rows == expected and not bad:
        retry = int((status / f"{name}.ok").read_text().strip())
        state = "成功" if retry == 0 else "重试后成功"
    elif (status / f"{name}.ok").exists():
        state = "待判断"
    else:
        state = "跳过"
    counts[state] += 1
    lines.append(f"| {name} | {state} | {rows}/{expected} | {note} | `runs/{name}/` |")
text = ["# 夜间报告 2026-11-22", "",
        f"成功 {counts['成功']}　重试后成功 {counts['重试后成功']}　跳过 {counts['跳过']}　待判断 {counts['待判断']}", "",
        "| 运行 | 状态 | 任务数 | 末段指标（未做判据检验） | 位置 |", "|---|---|---|---|---|", *lines, "",
        "阶段 2 不在队列内：校准无候选通过，等使用者决定。"]
(ROOT / "queue" / "夜间报告_2026-11-22.md").write_text("\n".join(text) + "\n")
