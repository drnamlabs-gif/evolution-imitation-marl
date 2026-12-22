# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Isolates social/imitation learning's effect from evolution -- completes
the (evolution x social) 2x2 that the original 4 conditions in
../baldwin/train.py don't cover on their own:

                     no social        social (imitation_loss)
  no evolution       pure_rl          social_only (HERE)
  evolution          baldwin          baldwin_social

`social_only`: a population of pop_size individuals, each with its OWN
persistent PPO lineage (critic + optimizer, like pure_rl's single lineage,
just pop_size of them in parallel), each pulled via the SAME imitation_loss
used by baldwin_social toward the best-of-previous-generation individual --
but with NO selection and NO mutation ever applied. This answers "does
imitation have adaptive value under a non-stationary co-player on its own,
without evolution", independent of baldwin_social's answer to "does it add
value ON TOP OF evolution" (literature_review.md / discussion log).

Lamarckian by necessity, same reasoning as pure_rl (see that module's
docstring): since there's no evolutionary operator to reset genomes each
generation, the POST-learning weights must be written back into the
population, or every generation would simply forget what it just learned.
This is the one deliberate departure from baldwin/baldwin_social's
non-Lamarckian bookkeeping, and it is a necessity of removing evolution, not
an inconsistency -- pure_rl already established the same precedent as a
single lineage; here it's just pop_size lineages instead of one.

Reuses ../base (env) and ../baldwin (policy/ppo/evolution/BaldwinConfig)
unchanged -- no modification to baldwin/'s own files, so the existing n=30
validated results are untouched."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "base"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "baldwin"))

import numpy as np
import torch

from evolution import initial_population  # noqa: E402  (from ../baldwin)
from policy import MLPPolicy  # noqa: E402  (from ../baldwin)
from baldwin_config import BaldwinConfig  # noqa: E402  (from ../baldwin)
from train import (  # noqa: E402  (from ../baldwin -- NOT this file; see sweep_worker.py's
    make_env,            # module-name note on why this file is NOT called train.py)
    episodes_per_generation,
    derive_schedule,
    _lifetime_adapt,
    make_persistent_state,
)


def run(bcfg: BaldwinConfig):
    assert bcfg.condition == "social_only", bcfg.condition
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

    # bcfg.condition == "social_only" takes the same branch as
    # baldwin/baldwin_social in both of these (neither special-cases
    # "pure_rl" nor "pure_ec"), so social_only consumes exactly the same
    # per-generation env-step cost and the same shared total_env_steps
    # budget as every other condition -- see train.py:derive_schedule.
    schedule = derive_schedule(bcfg)
    n_generations = schedule["n_generations"]
    per_gen = episodes_per_generation(bcfg)

    population = initial_population(bcfg.pop_size, n_params, rng, bcfg.init_genome_scale)
    # One persistent (critic, policy_opt, value_opt) triple PER INDIVIDUAL --
    # same rationale as pure_rl's single persistent_state (ppo.py /
    # lifetime_learning.py docstrings): without this, each individual's
    # Adam momentum and critic would be silently reset every generation.
    persistent_states = [make_persistent_state(policy, bcfg) for _ in range(bcfg.pop_size)]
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
            fitnesses[i], _, segments_per_individual[i] = _lifetime_adapt(
                policy, env, bcfg, bcfg.n_lifetime_episodes,
                social_target=target, rng=rng, persistent_state=persistent_states[i],
            )
            # Write the POST-learning weights back into the population (see
            # module docstring: Lamarckian by necessity, no selection exists
            # to otherwise propagate anything across generations).
            population[i] = policy.get_flat_params().numpy()

        best_idx = int(np.argmax(fitnesses))
        best_genome_prev_gen = population[best_idx].copy()
        history.append(float(fitnesses[best_idx]))
        segment_history.append(segments_per_individual[best_idx])
        env_steps_history.append((gen + 1) * per_gen * bcfg.episode_length)
        print(f"[social_only] gen {gen}/{n_generations} (env_steps={env_steps_history[-1]}): "
              f"best={fitnesses.max():.2f} mean={fitnesses.mean():.2f}")

        # Deliberately no next_generation() call: no selection, no mutation.

    return history, segment_history, env_steps_history


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--pop-size", type=int, default=6)
    parser.add_argument("--total-env-steps", type=int, default=3000)
    parser.add_argument("--lifetime-episodes", type=int, default=2)
    parser.add_argument("--algo", default="ppo", choices=["ppo", "reinforce"])
    parser.add_argument("--regime-schedule", default="cyclic", choices=["cyclic", "random", "fixed"])
    parser.add_argument("--fixed-regime", default="flee_nearest")
    args = parser.parse_args()

    bcfg = BaldwinConfig(
        condition="social_only",
        pop_size=args.pop_size,
        total_env_steps=args.total_env_steps,
        n_lifetime_episodes=args.lifetime_episodes,
        algo=args.algo,
        env_regime_schedule=args.regime_schedule,
        env_fixed_regime=args.fixed_regime,
    )
    run(bcfg)
