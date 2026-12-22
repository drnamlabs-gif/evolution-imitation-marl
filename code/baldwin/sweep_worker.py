# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Single (condition, seed) sweep worker: runs training and writes two CSVs
under --out-dir: `<condition>_seed<seed>_generations.csv` (per-generation
best fitness) and `<condition>_seed<seed>_segments.csv` (per-generation,
per-regime-segment reward breakdown of the best individual, for measuring
post-shift recovery speed)."""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I compatibility

import torch

torch.set_num_threads(1)

from baldwin_config import BaldwinConfig  # noqa: E402
from train import run  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", required=True, choices=["pure_rl", "pure_ec", "baldwin", "baldwin_social"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pop-size", type=int, default=20)
    parser.add_argument("--total-env-steps", type=int, default=500_000)
    parser.add_argument("--lifetime-episodes", type=int, default=2)
    parser.add_argument("--algo", default="ppo", choices=["ppo", "reinforce"])
    parser.add_argument("--regime-schedule", default="cyclic", choices=["cyclic", "random", "fixed"])
    parser.add_argument("--fixed-regime", default="flee_nearest")
    parser.add_argument("--regime-pool", default=None, help="comma-separated regime names, e.g. flee_nearest")
    parser.add_argument("--regime-period", type=int, default=50, help="steps between regime shifts (frequency axis)")
    parser.add_argument("--label", default=None, help="override the tag used in output filenames")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    regime_pool = tuple(args.regime_pool.split(",")) if args.regime_pool else None

    bcfg = BaldwinConfig(
        condition=args.condition,
        seed=args.seed,
        pop_size=args.pop_size,
        total_env_steps=args.total_env_steps,
        n_lifetime_episodes=args.lifetime_episodes,
        algo=args.algo,
        env_regime_schedule=args.regime_schedule,
        env_fixed_regime=args.fixed_regime,
        env_regime_pool=regime_pool,
        env_regime_period=args.regime_period,
    )

    history, segment_history, env_steps_history = run(bcfg)

    label = args.label or args.regime_schedule
    tag = f"{args.condition}_{label}"
    gen_path = os.path.join(args.out_dir, f"{tag}_seed{args.seed}_generations.csv")
    with open(gen_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "label", "regime_schedule", "seed", "generation", "env_steps", "best_fitness"])
        for gen, (fitness, env_steps) in enumerate(zip(history, env_steps_history)):
            w.writerow([args.condition, label, args.regime_schedule, args.seed, gen, env_steps, fitness])

    seg_path = os.path.join(args.out_dir, f"{tag}_seed{args.seed}_segments.csv")
    with open(seg_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "label", "regime_schedule", "seed", "generation", "env_steps", "segment_index", "regime", "segment_reward"])
        for gen, (segments, env_steps) in enumerate(zip(segment_history, env_steps_history)):
            if segments is None:
                continue
            for seg_idx, (regime, reward) in enumerate(segments):
                w.writerow([args.condition, label, args.regime_schedule, args.seed, gen, env_steps, seg_idx, regime, reward])

    print(f"done: {tag} seed={args.seed} -> {gen_path}, {seg_path}")


if __name__ == "__main__":
    main()
