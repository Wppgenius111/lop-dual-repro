#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/experiments/lop-dual-repro
PY=/mnt/d/envs/torch-base/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p runs/cifar100_logs

echo "Waiting for s2_calibration_v2/selected.json ..."
while [ ! -f runs/s2_calibration_v2/selected.json ]; do
  sleep 15
done
echo "S2 calibration done; starting CIFAR-100 0.25x ResNet-18 seed 0 (2 concurrent)..."

$PY stage6_cifar100/run_cifar100.py --method nointv --width-scale 0.25 --seed 0 --name s5_c100_025x_nointv_s0 > runs/cifar100_logs/nointv_s0.log 2>&1 &
$PY stage6_cifar100/run_cifar100.py --method gmixup --width-scale 0.25 --seed 0 --name s5_c100_025x_gmixup_s0 > runs/cifar100_logs/gmixup_s0.log 2>&1 &
wait

$PY stage6_cifar100/run_cifar100.py --method reinit --width-scale 0.25 --seed 0 --name s5_c100_025x_reinit_s0 > runs/cifar100_logs/reinit_s0.log 2>&1 &
$PY stage6_cifar100/run_cifar100.py --method reinit_gmixup --width-scale 0.25 --seed 0 --name s5_c100_025x_reinit_gmixup_s0 > runs/cifar100_logs/reinit_gmixup_s0.log 2>&1 &
wait
touch runs/cifar100_logs/SEED0_DONE
