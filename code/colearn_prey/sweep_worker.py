# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Single (condition, seed) worker for the CO-LEARNING PREY variant
(robustness setting: co-learning opponent). Same pattern as ../evasion/sweep_worker.py: the
six published training loops run byte-identically; only make_env is swapped
so the prey is a persistent learning agent instead of a scripted scheduler.

CSV output schema matches ../baldwin/sweep_worker.py."""

import argparse
import csv
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "base"))
sys.path.insert(0, os.path.join(_HERE, "..", "baldwin"))
sys.path.insert(0, os.path.join(_HERE, "..", "social_only"))
sys.path.insert(0, os.path.join(_HERE, "..", "evo_imitation_only"))
sys.path.insert(0, _HERE)

import torch

torch.set_num_threads(1)

from colearn_env import CoLearnPreyEnv  # noqa: E402
from config import PredatorPreyConfig  # noqa: E402  (../base)
from baldwin_config import BaldwinConfig  # noqa: E402  (../baldwin)

import train as train_baldwin  # noqa: E402  (../baldwin/train.py)
import train_social_only  # noqa: E402  (../social_only)
import train_evo_imitation_only  # noqa: E402  (../evo_imitation_only)


def make_colearn_env(seed, regime_schedule="cyclic", fixed_regime="flee_nearest",
                     regime_pool=None, episode_length=250, regime_period=50):
    """Drop-in replacement for baldwin/train.py:make_env. The regime_*
    arguments are accepted for signature compatibility but ignored: the
    prey's non-stationarity is endogenous (it learns), not scheduled."""
    cfg = PredatorPreyConfig(
        n_predators=3,
        n_prey=1,
        max_steps=episode_length,
        regime_schedule="fixed",  # scheduler is unused; keep base init happy
        fixed_regime="flee_nearest",
        seed=seed,
    )
    return CoLearnPreyEnv(cfg)


train_baldwin.make_env = make_colearn_env
train_social_only.make_env = make_colearn_env
train_evo_imitation_only.make_env = make_colearn_env

RUNNERS = {
    "pure_rl": train_baldwin.run,
    "pure_ec": train_baldwin.run,
    "baldwin": train_baldwin.run,
    "baldwin_social": train_baldwin.run,
    "social_only": train_social_only.run,
    "evo_imitation_only": train_evo_imitation_only.run,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", required=True, choices=sorted(RUNNERS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pop-size", type=int, default=20)
    parser.add_argument("--total-env-steps", type=int, default=500_000)
    parser.add_argument("--lifetime-episodes", type=int, default=2)
    parser.add_argument("--algo", default="ppo", choices=["ppo", "reinforce"])
    parser.add_argument("--label", default=None)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    bcfg = BaldwinConfig(
        condition=args.condition,
        seed=args.seed,
        pop_size=args.pop_size,
        total_env_steps=args.total_env_steps,
        n_lifetime_episodes=args.lifetime_episodes,
        algo=args.algo,
    )

    history, segment_history, env_steps_history = RUNNERS[args.condition](bcfg)

    label = args.label or "colearn"
    tag = f"{args.condition}_{label}"
    gen_path = os.path.join(args.out_dir, f"{tag}_seed{args.seed}_generations.csv")
    with open(gen_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "label", "regime_schedule", "seed", "generation", "env_steps", "best_fitness"])
        for gen, (fitness, env_steps) in enumerate(zip(history, env_steps_history)):
            w.writerow([args.condition, label, "colearn", args.seed, gen, env_steps, fitness])

    seg_path = os.path.join(args.out_dir, f"{tag}_seed{args.seed}_segments.csv")
    with open(seg_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "label", "regime_schedule", "seed", "generation", "env_steps", "segment_index", "regime", "segment_reward"])
        for gen, (segments, env_steps) in enumerate(zip(segment_history, env_steps_history)):
            if segments is None:
                continue
            for seg_idx, (regime, reward) in enumerate(segments):
                w.writerow([args.condition, label, "colearn", args.seed, gen, env_steps, seg_idx, regime, reward])

    print(f"done: {tag} seed={args.seed} -> {gen_path}, {seg_path}")


if __name__ == "__main__":
    main()
