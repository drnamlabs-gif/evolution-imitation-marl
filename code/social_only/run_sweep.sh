#!/usr/bin/env bash
# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Runs the social_only condition across n=30 seeds, same budget/pop_size as
# ../baldwin/run_sweep.sh's 4 conditions, so results are directly comparable.
# Writes CSVs to ./results (kept separate from ../baldwin/results so the
# existing validated n=30 sweep is never touched); merge into
# ../baldwin/results only once these are reviewed.
set -u
cd "$(dirname "$0")"

PY="../../.venv/Scripts/python.exe"
SEEDS=$(seq 0 29)        # n=30 -- match the power analysis already used for the 4-condition sweep
POP_SIZE=20
TOTAL_ENV_STEPS=500000   # SAME shared budget as ../baldwin/run_sweep.sh
LIFETIME_EPISODES=2
MAX_PARALLEL=12

mkdir -p results

n_running() { jobs -rp | wc -l; }

launched=0
for seed in $SEEDS; do
  while [ "$(n_running)" -ge "$MAX_PARALLEL" ]; do
    wait -n
  done
  log="results/social_only_seed${seed}.log"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" sweep_worker.py \
    --seed "$seed" \
    --pop-size $POP_SIZE --total-env-steps $TOTAL_ENV_STEPS --lifetime-episodes $LIFETIME_EPISODES \
    --out-dir results > "$log" 2>&1 &
  launched=$((launched + 1))
done

echo "launched ${launched} jobs (max $MAX_PARALLEL concurrent)"
wait
echo "ALL_SWEEP_JOBS_DONE"
