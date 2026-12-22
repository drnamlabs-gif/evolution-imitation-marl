#!/usr/bin/env bash
# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Baseline control sweep: pure_rl (PPO) and pure_ec ONLY, on both a
# stationary environment (prey never changes strategy) and the shifting
# (cyclic regime) environment, to measure how much each mechanism's
# performance degrades purely from co-player non-stationarity -- BEFORE any
# Baldwin / social-learning claims.
set -u
cd "$(dirname "$0")"

PY="../../.venv/Scripts/python.exe"
CONDITIONS="pure_rl pure_ec"
SEEDS=$(seq 0 29)        # n=30 seeds, matching run_sweep.sh's power-analysis-driven choice
POP_SIZE=20
TOTAL_ENV_STEPS=500000   # match the main sweep's shared budget (run_sweep.sh)
LIFETIME_EPISODES=2
MAX_PARALLEL=28

mkdir -p results_baseline

n_running() { jobs -rp | wc -l; }

# NOTE: only the STATIONARY (single-regime, whole-250-step-episode) side is
# run here. The "shifting" comparator reuses the existing 5-regime cyclic
# sweep already in ../results/ (condition in {pure_rl, pure_ec}) -- see
# analyze_baseline.py, which compares stationary total-fitness/5 (per
# 50-step-equivalent) against the shifting run's segment_index=0
# (flee_nearest, pre-shift) reward, for an apples-to-apples same-regime
# comparison instead of confounding on overall regime-mix difficulty.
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
echo "ALL_BASELINE_JOBS_DONE"
