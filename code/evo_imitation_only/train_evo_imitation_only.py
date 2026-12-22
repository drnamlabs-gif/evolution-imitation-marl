# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""evo_imitation_only: evolution (selection + mutation, identical to
../baldwin/evolution.py) + imitation-driven lifetime adaptation (see
imitation_only_lifetime.py) -- the FULL RL mechanism (value function, GAE,
PPO surrogate) is still used, but the reward it optimizes is entirely
imitation-sourced, never the environment's task reward (Heyes-style "same
mechanism, socially-biased input", not naive behavioral cloning -- see that
module's docstring). Together with the existing conditions this completes a
1-factor/4-level picture of WHICH lifetime mechanism matters under
evolution:

  pure_ec             evolution, no lifetime learning at all
  baldwin              evolution + individual RL (task reward)
  evo_imitation_only   evolution + RL driven by imitation reward only       <- HERE
  baldwin_social       evolution + individual RL (task reward) + imitation

baldwin vs baldwin_social already showed imitation adds nothing on top of
RL (null, see ../social_only/analyze_2x2.py). This condition asks the
complementary question: can an imitation-sourced reward SUBSTITUTE for the
task reward under evolution, or does removing the agent's own task-reward
signal entirely collapse performance back toward pure_ec?

Non-Lamarckian, same as baldwin/baldwin_social: only the pre-learning
genome is selected/mutated/inherited; the within-lifetime imitation-updated
weights are discarded every generation (standard population/genome
bookkeeping, unlike social_only's necessarily-Lamarckian persistence, which
only applies because social_only removes evolution/selection entirely)."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "base"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "baldwin"))

import numpy as np
import torch

from evolution import initial_population, next_generation  # noqa: E402  (from ../baldwin)
from policy import MLPPolicy  # noqa: E402  (from ../baldwin)
from baldwin_config import BaldwinConfig  # noqa: E402  (from ../baldwin)
from train import make_env, episodes_per_generation, derive_schedule  # noqa: E402  (from ../baldwin)

from imitation_only_lifetime import lifetime_imitation_only


def run(bcfg: BaldwinConfig):
    assert bcfg.condition == "evo_imitation_only", bcfg.condition
    rng = np.random.default_rng(bcfg.seed)
    torch.manual_seed(bcfg.seed)

    env = make_env(
        bcfg.seed,
        regime_schedule=bcfg.env_regime_schedule,
        fixed_regime=bcfg.env_fixed_regime,
        regime_pool=bcfg.env_regime_pool,
        episode_length=bcfg.episode_length,
    )
    obs_dim = env.observation_space(env.possible_agents[0]).shape[0]
    policy = MLPPolicy(obs_dim, act_dim=2, hidden=bcfg.hidden)
    n_params = policy.num_params()

    history = []
    segment_history = []
    env_steps_history = []

    # "evo_imitation_only" hits the same generic branch as baldwin/
    # baldwin_social in both of these (neither special-cases pure_rl/
    # pure_ec), so it consumes the identical per-generation env-step cost
    # and the same shared total_env_steps budget as every other condition.
    schedule = derive_schedule(bcfg)
    n_generations = schedule["n_generations"]
    per_gen = episodes_per_generation(bcfg)

    population = initial_population(bcfg.pop_size, n_params, rng, bcfg.init_genome_scale)
    best_genome_prev_gen = None

    for gen in range(n_generations):
        fitnesses = np.zeros(bcfg.pop_size)
        segments_per_individual = [None] * bcfg.pop_size

        for i, genome in enumerate(population):
            policy.set_flat_params(genome)
            target = (
                torch.as_tensor(best_genome_prev_gen, dtype=torch.float32)
                if best_genome_prev_gen is not None
                else None
            )
            fitnesses[i], _, segments_per_individual[i] = lifetime_imitation_only(
                policy, env, bcfg, bcfg.n_lifetime_episodes, social_target=target,
            )
            # genome (pre-learning) is untouched here -- non-Lamarckian,
            # identical bookkeeping to baldwin/baldwin_social.

        best_idx = int(np.argmax(fitnesses))
        best_genome_prev_gen = population[best_idx].copy()
        history.append(float(fitnesses[best_idx]))
        segment_history.append(segments_per_individual[best_idx])
        env_steps_history.append((gen + 1) * per_gen * bcfg.episode_length)
        print(f"[evo_imitation_only] gen {gen}/{n_generations} (env_steps={env_steps_history[-1]}): "
              f"best={fitnesses.max():.2f} mean={fitnesses.mean():.2f}")

        population = next_generation(population, fitnesses, bcfg, rng)

    return history, segment_history, env_steps_history


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--pop-size", type=int, default=6)
    parser.add_argument("--total-env-steps", type=int, default=3000)
    parser.add_argument("--lifetime-episodes", type=int, default=2)
    parser.add_argument("--regime-schedule", default="cyclic", choices=["cyclic", "random", "fixed"])
    parser.add_argument("--fixed-regime", default="flee_nearest")
    args = parser.parse_args()

    bcfg = BaldwinConfig(
        condition="evo_imitation_only",
        pop_size=args.pop_size,
        total_env_steps=args.total_env_steps,
        n_lifetime_episodes=args.lifetime_episodes,
        env_regime_schedule=args.regime_schedule,
        env_fixed_regime=args.fixed_regime,
    )
    run(bcfg)
