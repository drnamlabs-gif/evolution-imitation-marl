# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Single (condition, seed) worker for the EVASION domain (robustness
setting: second task). Supports ALL SIX published conditions by reusing the three
existing training loops BYTE-IDENTICALLY -- only make_env is swapped for the
evasion factory, so any cross-domain difference is a pure task effect.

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

from evasion_env import EvasionConfig, EvasionEnv, HUNTER_STRATEGIES  # noqa: E402
from baldwin_config import BaldwinConfig  # noqa: E402  (../baldwin)

import train as train_baldwin  # noqa: E402  (../baldwin/train.py)
import train_social_only  # noqa: E402  (../social_only)
import train_evo_imitation_only  # noqa: E402  (../evo_imitation_only)


def make_evasion_env(seed, regime_schedule="cyclic", fixed_regime="chase_nearest",
                     regime_pool=None, episode_length=250, regime_period=50):
    """Drop-in replacement for baldwin/train.py:make_env. The main domain's
    default fixed_regime name is mapped to its evasion counterpart so the
    unchanged condition code paths work verbatim."""
    if fixed_regime not in HUNTER_STRATEGIES:
        fixed_regime = "chase_nearest"
    kwargs = dict(
        n_evaders=3,
        n_hunters=1,
        max_steps=episode_length,
        regime_schedule=regime_schedule,
        fixed_regime=fixed_regime,
        regime_period=regime_period,
        seed=seed,
    )
    if regime_pool is not None:
        kwargs["regime_pool"] = tuple(regime_pool)
    return EvasionEnv(EvasionConfig(**kwargs))


# Swap the env factory in EVERY module namespace that binds it; the training
# loops themselves are untouched.
train_baldwin.make_env = make_evasion_env
train_social_only.make_env = make_evasion_env
train_evo_imitation_only.make_env = make_evasion_env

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
    parser.add_argument("--regime-schedule", default="cyclic", choices=["cyclic", "random", "fixed"])
    parser.add_argument("--fixed-regime", default="chase_nearest")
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
        env_regime_schedule=args.regime_schedule,
        env_fixed_regime=args.fixed_regime,
    )

    history, segment_history, env_steps_history = RUNNERS[args.condition](bcfg)

    label = args.label or f"evasion_{args.regime_schedule}"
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
