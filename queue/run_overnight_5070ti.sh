#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/experiments/lop-dual-repro
PY=/mnt/d/envs/torch-base/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=/mnt/d/experiments/lop-dual-repro

echo "[$(date)] Overnight queue started. Waiting for s1b_logs/ALL_DONE if still running..."
while tmux has-session -t lop-s1b 2>/dev/null && [ ! -f runs/s1b_logs/ALL_DONE ]; do
  sleep 20
done
echo "[$(date)] Stage 1b diagnostic finished. Starting Stage 2 formal (5 seeds, 200 tasks)..."

# Batch 1a: Stage 2 No Intv (5 seeds parallel)
for s in 0 1 2 3 4; do
  $PY -m lop.toy_run --stage s2 --cond nointv --seed $s --tasks 200 --name s2_nointv_seed$s \
    --init-gain 1.3 --n-train 10000 --optimizer sgd --lr 0.01 --momentum 0.9 --epochs 100 \
    > runs/night_logs/s2_nointv_seed$s.log 2>&1 &
done
wait
echo "[$(date)] Stage 2 No Intv done. Starting Stage 2 Reinit (5 seeds parallel)..."

# Batch 1b: Stage 2 Reinit (5 seeds parallel, step 10)
for s in 0 1 2 3 4; do
  $PY -m lop.toy_run --stage s2 --cond reinit --seed $s --tasks 200 --step 10 --name s2_reinit_seed$s \
    --init-gain 1.3 --n-train 10000 --optimizer sgd --lr 0.01 --momentum 0.9 --epochs 100 \
    > runs/night_logs/s2_reinit_seed$s.log 2>&1 &
done
wait
echo "[$(date)] Stage 2 formal complete. Starting Stage 1b formal (5 seeds, 1000 tasks)..."

# Batch 2a: Stage 1b formal No Intv (5 seeds parallel)
for s in 0 1 2 3 4; do
  $PY -m lop.toy_run --stage s1 --cond nointv --seed $s --tasks 1000 --name s1b_formal_nointv_seed$s \
    --init-gain 1.6666666666666667 --n-train 2000 --optimizer sgd --lr 0.05 --momentum 0.9 --epochs 100 \
    > runs/night_logs/s1b_formal_nointv_seed$s.log 2>&1 &
done
wait
echo "[$(date)] Stage 1b formal No Intv done. Starting Stage 1b formal Reinit (5 seeds parallel)..."

# Batch 2b: Stage 1b formal Reinit (5 seeds parallel, step 10)
for s in 0 1 2 3 4; do
  $PY -m lop.toy_run --stage s1 --cond reinit --seed $s --tasks 1000 --step 10 --name s1b_formal_reinit_seed$s \
    --init-gain 1.6666666666666667 --n-train 2000 --optimizer sgd --lr 0.05 --momentum 0.9 --epochs 100 \
    > runs/night_logs/s1b_formal_reinit_seed$s.log 2>&1 &
done
wait

echo "[$(date)] All overnight batches finished! Generating summary..."
$PY - <<'PY'
from pathlib import Path
import pandas as pd

runs = (
    [f"s2_nointv_seed{s}" for s in range(5)] +
    [f"s2_reinit_seed{s}" for s in range(5)] +
    [f"s1b_formal_nointv_seed{s}" for s in range(5)] +
    [f"s1b_formal_reinit_seed{s}" for s in range(5)]
)
lines = ["# 夜间报告 2026-11-27（5070 Ti）\n", "| 运行 | 状态 | 任务数 | 末段训练 | 末段测试 | 末段训练前 FTLE-A |", "|---|---|---:|---:|---:|---:|"]
for r in runs:
    p = Path("runs") / r
    done = "成功" if (p / "DONE").exists() else "未完成"
    if (p / "metrics.csv").exists():
        df = pd.read_csv(p / "metrics.csv")
        tail = df.tail(max(1, len(df) // 10))
        lines.append(f"| {r} | {done} | {len(df)} | {tail['train_acc'].mean():.3f} | {tail['test_acc'].mean():.3f} | {tail['ftleA_mean'].mean():.2f} |")
    else:
        lines.append(f"| {r} | {done} | 0 | - | - | - |")
Path("queue/夜间报告_2026-11-27.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
PY
touch queue/OVERNIGHT_DONE
