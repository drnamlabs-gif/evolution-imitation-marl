#!/usr/bin/env bash
# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Stationary control for social_only, mirroring
# ../baldwin/run_baseline_sweep_extended.sh -- same single-element-
# regime-pool trick (stationary co-player, same 50-step segment structure
# as the shifting condition). Needed to test whether social_only's
# advantage over pure_rl under the shifting regime (p=0.024, see
# analyze_2x2.py) is specific to co-player non-stationarity, or would
# appear identically under a stationary co-player.
set -u
cd "$(dirname "$0")"

PY="../../.venv/Scripts/python.exe"
SEEDS=$(seq 0 29)
POP_SIZE=20
TOTAL_ENV_STEPS=500000
LIFETIME_EPISODES=2
MAX_PARALLEL=12

mkdir -p results_baseline

n_running() { jobs -rp | wc -l; }

launched=0
for seed in $SEEDS; do
  while [ "$(n_running)" -ge "$MAX_PARALLEL" ]; do
    wait -n
  done
  log="results_baseline/social_only_stationary_seed${seed}.log"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" sweep_worker.py \
    --seed "$seed" \
    --pop-size $POP_SIZE --total-env-steps $TOTAL_ENV_STEPS --lifetime-episodes $LIFETIME_EPISODES \
    --regime-schedule cyclic --label stationary --regime-pool flee_nearest \
    --out-dir results_baseline > "$log" 2>&1 &
  launched=$((launched + 1))
done

echo "launched ${launched} jobs (max $MAX_PARALLEL concurrent)"
wait
echo "ALL_SOCIAL_ONLY_BASELINE_JOBS_DONE"
