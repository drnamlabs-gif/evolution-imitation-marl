#!/usr/bin/env bash
# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Extends run_baseline_sweep.sh's stationary control to baldwin and
# baldwin_social (originally only pure_rl/pure_ec were run stationary).
# Needed to test whether the evolution x imitation interaction found under
# the shifting regime (see ../social_only/analyze_2x2.py) is a genuine
# signature of co-player non-stationarity, or would appear identically
# under a stationary co-player -- in which case it would have nothing to
# do with "adapting to change" at all. Same stationary-via-single-element-
# regime-pool trick as run_baseline_sweep.sh, so segments stay
# apples-to-apples comparable.
set -u
cd "$(dirname "$0")"

PY="../../.venv/Scripts/python.exe"
CONDITIONS="baldwin baldwin_social"
SEEDS=$(seq 0 29)
POP_SIZE=20
TOTAL_ENV_STEPS=500000
LIFETIME_EPISODES=2
MAX_PARALLEL=12

mkdir -p results_baseline

n_running() { jobs -rp | wc -l; }

launched=0
for cond in $CONDITIONS; do
  for seed in $SEEDS; do
    while [ "$(n_running)" -ge "$MAX_PARALLEL" ]; do
      wait -n
    done
    log="results_baseline/${cond}_stationary_seed${seed}.log"
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" sweep_worker.py \
      --condition "$cond" --seed "$seed" \
      --pop-size $POP_SIZE --total-env-steps $TOTAL_ENV_STEPS --lifetime-episodes $LIFETIME_EPISODES \
      --regime-schedule cyclic --label stationary --regime-pool flee_nearest \
      --out-dir results_baseline > "$log" 2>&1 &
    launched=$((launched + 1))
  done
done

echo "launched ${launched} jobs (max $MAX_PARALLEL concurrent)"
wait
echo "ALL_BASELINE_EXTENDED_JOBS_DONE"
