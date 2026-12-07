#!/bin/bash
cd /opt/jinpingwei/data/experiments/lop-dual-repro
echo $$ > queue/pid
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
{ for s in 0 1 2 3 4; do echo nointv $s 1; done; for s in 0 1 2 3 4; do echo reinit $s 10; done; } | xargs -P 8 -L 1 queue/job.sh
/opt/jinpingwei/data/envs/rl_paradigms/bin/python queue/report.py > queue/report.log 2>&1
touch queue/QUEUE_DONE
