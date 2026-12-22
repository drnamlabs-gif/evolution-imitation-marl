#!/usr/bin/env bash
# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Runs the evo_imitation_only condition across n=30 seeds, same budget/pop_size
# as ../baldwin/run_sweep.sh and ../social_only/run_sweep.sh, for direct
# comparability. Capped at 12 parallel workers (see ../social_only/run_sweep.sh
# -- 28 was too heavy on this machine).
set -u
cd "$(dirname "$0")"

PY="../../.venv/Scripts/python.exe"
SEEDS=$(seq 0 29)
POP_SIZE=20
TOTAL_ENV_STEPS=500000
LIFETIME_EPISODES=2
MAX_PARALLEL=12

mkdir -p results

n_running() { jobs -rp | wc -l; }

launched=0
for seed in $SEEDS; do
  while [ "$(n_running)" -ge "$MAX_PARALLEL" ]; do
    wait -n
  done
  log="results/evo_imitation_only_seed${seed}.log"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" sweep_worker.py \
    --seed "$seed" \
    --pop-size $POP_SIZE --total-env-steps $TOTAL_ENV_STEPS --lifetime-episodes $LIFETIME_EPISODES \
    --out-dir results > "$log" 2>&1 &
  launched=$((launched + 1))
done

echo "launched ${launched} jobs (max $MAX_PARALLEL concurrent)"
wait
echo "ALL_SWEEP_JOBS_DONE"
