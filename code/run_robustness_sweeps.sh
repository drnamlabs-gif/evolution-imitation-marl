#!/usr/bin/env bash
# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Robustness sweeps, 4 experiments:
#   X1 evasion domain       -- all 6 conditions            
#   X2 co-learning prey     -- all 6 conditions            
#   X3 lifetime window 6/10 -- baldwin vs baldwin_social   
#   X4 lamarckian +/- social                               
# 30 seeds/condition, published hyperparams (pop 20, 500k shared env steps,
# window 2 except X3). Skips any (condition,seed) whose CSV already exists.
set -u
cd "$(dirname "$0")"

PY="../.venv/Scripts/python.exe"
SEEDS=$(seq 0 29)
POP=20
STEPS=500000
MAX_PARALLEL=16

n_running() { jobs -rp | wc -l; }

throttle() {
  while [ "$(n_running)" -ge "$MAX_PARALLEL" ]; do
    wait -n
  done
}

launch() { # launch <workdir> <outdir> <tagfile-prefix> <worker args...>
  local wdir="$1"; local outdir="$2"; local donefile="$3"; shift 3
  if [ -f "$outdir/${donefile}_generations.csv" ]; then
    return
  fi
  throttle
  mkdir -p "$outdir"
  ( cd "$wdir" && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "../$PY" -I sweep_worker.py "$@" ) \
      > "$outdir/${donefile}.log" 2>&1 &
}

# ---- X3: lifetime window (no new code; baldwin worker) ----
for win in 6 10; do
  for cond in baldwin baldwin_social; do
    for seed in $SEEDS; do
      launch baldwin baldwin/results_window "${cond}_win${win}_seed${seed}" \
        --condition "$cond" --seed "$seed" --pop-size $POP --total-env-steps $STEPS \
        --lifetime-episodes "$win" --label "win${win}" --out-dir results_window
    done
  done
done

# ---- X4: lamarckian ----
for cond in lamarckian lamarckian_social; do
  for seed in $SEEDS; do
    launch lamarckian lamarckian/results "${cond}_cyclic_seed${seed}" \
      --condition "$cond" --seed "$seed" --pop-size $POP --total-env-steps $STEPS \
      --lifetime-episodes 2 --out-dir results
  done
done

# ---- X1: evasion domain, all 6 conditions ----
for cond in pure_rl pure_ec baldwin baldwin_social social_only evo_imitation_only; do
  for seed in $SEEDS; do
    launch evasion evasion/results "${cond}_evasion_cyclic_seed${seed}" \
      --condition "$cond" --seed "$seed" --pop-size $POP --total-env-steps $STEPS \
      --lifetime-episodes 2 --out-dir results
  done
done

# ---- X2: co-learning prey, all 6 conditions ----
for cond in pure_rl pure_ec baldwin baldwin_social social_only evo_imitation_only; do
  for seed in $SEEDS; do
    launch colearn_prey colearn_prey/results "${cond}_colearn_seed${seed}" \
      --condition "$cond" --seed "$seed" --pop-size $POP --total-env-steps $STEPS \
      --lifetime-episodes 2 --out-dir results
  done
done

wait
echo "ALL_ROBUSTNESS_SWEEP_JOBS_DONE"
