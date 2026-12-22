# Evolution Makes Lifetime Learning and Imitation Unnecessary in Multiagent Reinforcement Learning

Code and per-seed results for the paper of the same title by Nam H. Le.

A team of predators with one shared neural policy is evolved, trained by PPO within
its lifetime (Baldwinian or Lamarckian), taught by imitating the previous
generation's best, or any combination, against a prey whose strategy shifts on a
controlled schedule. Two matched controls score a selection-only algorithm and a
set of independent learners exactly like the hybrids they are compared with.

## Layout

```
requirements.txt
code/base/                 predator-prey environment (PettingZoo ParallelEnv), scripted prey regimes
code/baldwin/              pure-RL, pure-EC, Baldwin, Baldwin+social; lifetime-window variants
code/social_only/          social-only (imitation without selection) and cross-condition analysis
code/evo_imitation_only/   selection + lifetime learning from imitation reward only
code/lamarckian/           Lamarckian variants of Baldwin and Baldwin+social
code/evasion/              second task: evaders against a scripted hunter
code/colearn_prey/         co-learning opponent: the prey is a persistent PPO learner
code/memory_ablation/      preliminary frame-stacking check
code/matched_controls/     ec-matched and rl-pop controls, statistics and figure
code/run_robustness_sweeps.sh   driver for the evasion, co-learning, window and Lamarckian sweeps
```

Every `results*/` directory holds one `<condition>_<label>_seed<N>_generations.csv`
per run (30 seeds, `0`-`29`): best and mean fitness per generation or episode
against environment steps. Per-segment logs are included for seed 0 of the
shifting runs only (used for the single-run figure); the rest can be regenerated.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10+. Everything runs on CPU.

## Reproduce the statistics and figures from the included results

```bash
cd code/matched_controls/analysis
python matched_stats.py        # matched vs unmatched comparisons, both co-player regimes
python fig_matched.py          # the matched-protocol figure

cd ../../social_only
python analyze_2x2.py          # comparisons under each condition's own protocol
python make_paper_figures.py   # remaining figures
cd ../evo_imitation_only && python analyze_mechanism.py
```

The per-seed summary used throughout is the mean of the best fitness over the last
20% of the 500,000-step environment budget. Tests are Welch's t, Mann-Whitney U and
Cohen's d.

## Retrain from scratch

Each `run_*.sh` launches 30 seeds per condition with a configurable number of
parallel workers; every condition uses the same 500,000-step budget.

```bash
cd code/baldwin            && ./run_sweep.sh                    # pure-RL, pure-EC, Baldwin, Baldwin+social
cd code/baldwin            && ./run_baseline_sweep_extended.sh  # stationary co-player
cd code/social_only        && ./run_sweep.sh && ./run_baseline_sweep.sh
cd code/evo_imitation_only && ./run_sweep.sh
cd code                    && ./run_robustness_sweeps.sh        # evasion, co-learning, windows, Lamarckian
python code/matched_controls/fair_controls.py --condition ec_matched --seed 0 --out results
python code/matched_controls/fair_controls.py --condition rl_pop     --seed 0 --out results
```

Add `--label stationary --regime-pool flee_nearest` (see `fair_controls.py`) for the
stationary-co-player controls.

## License

MIT. See `LICENSE`.
