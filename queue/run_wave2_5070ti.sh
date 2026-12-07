#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/experiments/lop-dual-repro
PY=/mnt/d/envs/torch-base/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=/mnt/d/experiments/lop-dual-repro

run_pool() {
  local max_jobs=$1
  shift
  local active=0
  for cmd in "$@"; do
    eval "$cmd" &
    active=$((active + 1))
    if [ "$active" -ge "$max_jobs" ]; then
      wait -n || true
      active=$((active - 1))
    fi
  done
  wait
}

make_toy_cmd() {
  local name=$1
  shift
  echo "[ -f runs/${name}/DONE ] || $PY -m lop.toy_run $* --name ${name} > runs/wave2_logs/${name}.log 2>&1"
}

make_c100_cmd() {
  local name=$1
  shift
  echo "[ -f runs/${name}/DONE ] || $PY stage6_cifar100/run_cifar100.py $* --name ${name} > runs/wave2_logs/${name}.log 2>&1"
}

# ==================== STAGE 3: WIDTH SWEEP ====================
echo "[$(date)] === Starting Stage 3: Width Sweep (18 runs, 6 concurrent) ==="
S3_CMDS=()
for w in 30 100 300; do
  for s in 0 1 2; do
    S3_CMDS+=("$(make_toy_cmd "s3_s1_w${w}_seed${s}" --stage s1 --cond nointv --seed $s --tasks 1000 --width $w --init-gain 1.6666666666666667 --n-train 2000 --optimizer sgd --lr 0.05 --momentum 0.9 --epochs 100)")
  done
done
for w in 10 30 100; do
  for s in 0 1 2; do
    S3_CMDS+=("$(make_toy_cmd "s3_s2_w${w}_seed${s}" --stage s2 --cond nointv --seed $s --tasks 200 --width $w --init-gain 1.3 --n-train 10000 --optimizer sgd --lr 0.01 --momentum 0.9 --epochs 100)")
  done
done
run_pool 6 "${S3_CMDS[@]}"
touch runs/wave2_logs/STAGE3_DONE
echo "[$(date)] === Stage 3 DONE ==="

# ==================== STAGE 4: TOY G-MIXUP + ABLATION ====================
echo "[$(date)] === Starting Stage 4: Toy G-Mixup & Ablation (30 runs, 6 concurrent) ==="
S4_CMDS=()
for mode in mixup gmixup intra_mixup intra_gmixup; do
  for s in 0 1 2; do
    S4_CMDS+=("$(make_toy_cmd "s4_s1_${mode}_seed${s}" --stage s1 --cond nointv --seed $s --tasks 1000 --mixup-mode $mode --init-gain 1.6666666666666667 --n-train 2000 --optimizer sgd --lr 0.05 --momentum 0.9 --epochs 100)")
  done
done
for s in 0 1 2; do
  S4_CMDS+=("$(make_toy_cmd "s4_s1_reinit_gmixup_seed${s}" --stage s1 --cond reinit --step 10 --seed $s --tasks 1000 --mixup-mode gmixup --init-gain 1.6666666666666667 --n-train 2000 --optimizer sgd --lr 0.05 --momentum 0.9 --epochs 100)")
done
for mode in mixup gmixup intra_mixup intra_gmixup; do
  for s in 0 1 2; do
    S4_CMDS+=("$(make_toy_cmd "s4_s2_${mode}_seed${s}" --stage s2 --cond nointv --seed $s --tasks 200 --mixup-mode $mode --init-gain 1.3 --n-train 10000 --optimizer sgd --lr 0.01 --momentum 0.9 --epochs 100)")
  done
done
for s in 0 1 2; do
  S4_CMDS+=("$(make_toy_cmd "s4_s2_reinit_gmixup_seed${s}" --stage s2 --cond reinit --step 10 --seed $s --tasks 200 --mixup-mode gmixup --init-gain 1.3 --n-train 10000 --optimizer sgd --lr 0.01 --momentum 0.9 --epochs 100)")
done
run_pool 6 "${S4_CMDS[@]}"
touch runs/wave2_logs/STAGE4_DONE
echo "[$(date)] === Stage 4 DONE ==="

# ==================== STAGE 5: CIFAR-100 COMPLETION ====================
echo "[$(date)] === Starting Stage 5: CIFAR-100 0.25x (s1,s2) + 1.0x (s0) (12 runs, 2 concurrent) ==="
S5_CMDS=()
for s in 1 2; do
  for m in nointv gmixup reinit reinit_gmixup; do
    S5_CMDS+=("$(make_c100_cmd "s5_c100_025x_${m}_s${s}" --method $m --width-scale 0.25 --seed $s)")
  done
done
for m in nointv gmixup reinit reinit_gmixup; do
  S5_CMDS+=("$(make_c100_cmd "s5_c100_100x_${m}_s0" --method $m --width-scale 1.0 --seed 0)")
done
run_pool 2 "${S5_CMDS[@]}"
touch runs/wave2_logs/STAGE5_DONE
echo "[$(date)] === ALL WAVE 2 STAGES DONE ==="
