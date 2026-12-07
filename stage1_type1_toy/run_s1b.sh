#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/experiments/lop-dual-repro
PY=/mnt/d/envs/torch-base/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=/mnt/d/experiments/lop-dual-repro

mkdir -p runs/s1b_logs
$PY -m lop.toy_run --stage s1 --cond nointv --seed 0 --tasks 500 --name s1b_sgd_m09_lr005 \
  --init-gain 1.6666666666666667 --optimizer sgd --lr 0.05 --momentum 0.9 --epochs 100 \
  > runs/s1b_logs/s1b_sgd_m09_lr005.log 2>&1 &
$PY -m lop.toy_run --stage s1 --cond nointv --seed 0 --tasks 500 --name s1b_adam_1e3 \
  --init-gain 1.6666666666666667 --optimizer adam --lr 0.001 --epochs 100 \
  > runs/s1b_logs/s1b_adam_1e3.log 2>&1 &
$PY -m lop.toy_run --stage s1 --cond nointv --seed 0 --tasks 500 --name s1b_definit_sgdm \
  --optimizer sgd --lr 0.05 --momentum 0.9 --epochs 100 \
  > runs/s1b_logs/s1b_definit_sgdm.log 2>&1 &
$PY -m lop.toy_run --stage s1 --cond nointv --seed 0 --tasks 500 --name s1b_d13_e250 \
  --init-gain 1.6666666666666667 --optimizer sgd --lr 0.01 --momentum 0.0 --epochs 250 \
  > runs/s1b_logs/s1b_d13_e250.log 2>&1 &
wait
touch runs/s1b_logs/ALL_DONE
