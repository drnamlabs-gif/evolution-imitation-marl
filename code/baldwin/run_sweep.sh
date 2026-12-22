#!/usr/bin/env bash
# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Runs all (condition, seed) combos in parallel, each single-threaded, and
# writes CSVs to ./results. Logs each job to ./results/<job>.log.
set -u
cd "$(dirname "$0")"

PY="../../.venv/Scripts/python.exe"
CONDITIONS="pure_rl pure_ec baldwin baldwin_social"
SEEDS=$(seq 0 29)         # n=30 seeds/condition -- see power analysis in discussion log
POP_SIZE=20
TOTAL_ENV_STEPS=500000   # SHARED budget across all 4 conditions -- see train.py:derive_schedule
LIFETIME_EPISODES=2
MAX_PARALLEL=28          # leave a few cores free; 120 total jobs queue behind this cap

mkdir -p results

n_running() { jobs -rp | wc -l; }

launched=0
for cond in $CONDITIONS; do
  for seed in $SEEDS; do
    while [ "$(n_running)" -ge "$MAX_PARALLEL" ]; do
      wait -n
    done
    log="results/${cond}_seed${seed}.log"
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" sweep_worker.py \
      --condition "$cond" --seed "$seed" \
      --pop-size $POP_SIZE --total-env-steps $TOTAL_ENV_STEPS --lifetime-episodes $LIFETIME_EPISODES \
      --out-dir results > "$log" 2>&1 &
    launched=$((launched + 1))
  done
done

echo "launched ${launched} jobs (max $MAX_PARALLEL concurrent)"
wait
echo "ALL_SWEEP_JOBS_DONE"
