#!/bin/bash
# usage: job.sh <cond> <seed> <step> ; retries from checkpoint at most 2 times
ROOT=/opt/jinpingwei/data/experiments/lop-dual-repro
PY=/opt/jinpingwei/data/envs/rl_paradigms/bin/python
cond=$1; seed=$2; step=$3
name=s1_${cond}_seed${seed}
cd "$ROOT" || exit 1
mkdir -p "runs/$name" queue/status
for attempt in 0 1 2; do
  echo "$(date '+%F %T') attempt $attempt" >> "runs/$name/queue.log"
  taskset -c 32-63 "$PY" -m lop.toy_run --stage s1 --cond "$cond" --seed "$seed" --tasks 1000 --step "$step" \
    --init-gain 1.6666666666666667 --n-train 2000 --name "$name" >> "runs/$name/train.log" 2>&1
  code=$?
  echo "$(date '+%F %T') attempt $attempt exit $code" >> "runs/$name/queue.log"
  if [ -f "runs/$name/DONE" ]; then
    echo "$attempt" > "queue/status/$name.ok"
    exit 0
  fi
  sleep 20
done
echo "$code" > "queue/status/$name.failed"
exit 0
