#!/usr/bin/env bash
# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Runs pure_rl_memory across n=30 seeds, same total_env_steps budget as
# ../baldwin/results' pure_rl, for a direct comparison. pure_rl is a single
# lineage (no pop_size multiplier), so this is cheap -- still capped at 12
# parallel workers per the machine-load constraint used elsewhere.
set -u
cd "$(dirname "$0")"

PY="../../.venv/Scripts/python.exe"
SEEDS=$(seq 0 29)
TOTAL_ENV_STEPS=500000
STACK_K=4
MAX_PARALLEL=12

mkdir -p results

n_running() { jobs -rp | wc -l; }

launched=0
for seed in $SEEDS; do
  while [ "$(n_running)" -ge "$MAX_PARALLEL" ]; do
    wait -n
  done
  log="results/pure_rl_memory_seed${seed}.log"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" sweep_worker.py \
    --seed "$seed" \
    --total-env-steps $TOTAL_ENV_STEPS --stack-k $STACK_K \
    --out-dir results > "$log" 2>&1 &
  launched=$((launched + 1))
done

echo "launched ${launched} jobs (max $MAX_PARALLEL concurrent)"
wait
echo "ALL_SWEEP_JOBS_DONE"
