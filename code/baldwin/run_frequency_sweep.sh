#!/usr/bin/env bash
# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Frequency dose-response for pure_rl and pure_ec: tests whether the
# evolution-vs-RL gap (and later, the imitation-substitution effect) is a
# genuine signature of co-player non-stationarity -- i.e. does it scale
# with HOW OFTEN the co-player shifts, not just whether it shifts at all
# (stationary vs the single period=50 point already in ../results).
#
#   low frequency:  period=125 (~2 distinct regimes seen per 250-step episode)
#   high frequency: period=25  (~10 segments, pool cycled twice per episode)
#
# (stationary and period=50/"medium" already exist in results_baseline/
# and results/ respectively -- not rerun here.)
set -u
cd "$(dirname "$0")"

PY="../../.venv/Scripts/python.exe"
CONDITIONS="pure_rl pure_ec"
PERIODS="125 25"
SEEDS=$(seq 0 29)
POP_SIZE=20
TOTAL_ENV_STEPS=500000
LIFETIME_EPISODES=2
MAX_PARALLEL=12

mkdir -p results_frequency

n_running() { jobs -rp | wc -l; }

launched=0
for period in $PERIODS; do
  for cond in $CONDITIONS; do
    for seed in $SEEDS; do
      while [ "$(n_running)" -ge "$MAX_PARALLEL" ]; do
        wait -n
      done
      log="results_frequency/${cond}_period${period}_seed${seed}.log"
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" sweep_worker.py \
        --condition "$cond" --seed "$seed" \
        --pop-size $POP_SIZE --total-env-steps $TOTAL_ENV_STEPS --lifetime-episodes $LIFETIME_EPISODES \
        --regime-schedule cyclic --label "period${period}" --regime-period "$period" \
        --out-dir results_frequency > "$log" 2>&1 &
      launched=$((launched + 1))
    done
  done
done

echo "launched ${launched} jobs (max $MAX_PARALLEL concurrent)"
wait
echo "ALL_FREQUENCY_JOBS_DONE"
