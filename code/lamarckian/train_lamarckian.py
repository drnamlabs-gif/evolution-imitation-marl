# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Lamarckian variants of the two evolutionary+lifetime-learning conditions,
testing whether the results depend on Baldwinian inheritance:

  lamarckian        -- identical to baldwin EXCEPT the POST-learning weights
                        are written back into the genome before selection,
                        so acquired characteristics are inherited.
  lamarckian_social -- identical to baldwin_social with the same write-back.

Everything else (population size, selection, mutation, shared env-step
budget, fresh critic/optimizer per genome per generation) matches
../baldwin/train.py exactly, so any difference from the published baldwin /
baldwin_social results isolates the inheritance mode.

Reuses ../base (env) and ../baldwin (policy/ppo/evolution/BaldwinConfig)
unchanged -- no modification to baldwin/'s own files, so the existing n=30
validated results are untouched."""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "base"))
sys.path.insert(0, os.path.join(_HERE, "..", "baldwin"))

import numpy as np
import torch

from evolution import initial_population, next_generation  # noqa: E402
from policy import MLPPolicy  # noqa: E402
from baldwin_config import BaldwinConfig  # noqa: E402
from train import (  # noqa: E402  (../baldwin/train.py)
    make_env,
    episodes_per_generation,
    derive_schedule,
    _lifetime_adapt,
)


def run(bcfg: BaldwinConfig):
    assert bcfg.condition in ("lamarckian", "lamarckian_social"), bcfg.condition
    social = bcfg.condition == "lamarckian_social"
    rng = np.random.default_rng(bcfg.seed)
    torch.manual_seed(bcfg.seed)

    env = make_env(
        bcfg.seed,
        regime_schedule=bcfg.env_regime_schedule,
        fixed_regime=bcfg.env_fixed_regime,
        regime_pool=bcfg.env_regime_pool,
        episode_length=bcfg.episode_length,
        regime_period=bcfg.env_regime_period,
    )
    obs_dim = env.observation_space(env.possible_agents[0]).shape[0]
    policy = MLPPolicy(obs_dim, act_dim=2, hidden=bcfg.hidden)
    n_params = policy.num_params()

    history = []
    segment_history = []
    env_steps_history = []

    # Same per-generation env-step accounting as baldwin/baldwin_social: the
    # budget helpers only special-case "pure_rl"/"pure_ec", so lamarckian*
    # takes the lifetime-episodes branch exactly like baldwin*.
    schedule = derive_schedule(bcfg)
    per_gen = episodes_per_generation(bcfg)
    n_generations = schedule["n_generations"]

    population = initial_population(bcfg.pop_size, n_params, rng, bcfg.init_genome_scale)
    best_genome_prev_gen = None

    for gen in range(n_generations):
        fitnesses = np.zeros(bcfg.pop_size)
        segments_per_individual = [None] * bcfg.pop_size

        for i, genome in enumerate(population):
            policy.set_flat_params(genome)
            target = None
            if social and best_genome_prev_gen is not None:
                target = torch.as_tensor(best_genome_prev_gen, dtype=torch.float32)
            fitnesses[i], _, segments_per_individual[i] = _lifetime_adapt(
                policy, env, bcfg, bcfg.n_lifetime_episodes,
                social_target=target, rng=rng,
            )
            # THE Lamarckian step: acquired (post-learning) weights are
            # inherited -- written back into the genome that selection and
            # mutation will act on. This is the ONLY difference from baldwin.
            population[i] = policy.get_flat_params().numpy()

        best_idx = int(np.argmax(fitnesses))
        best_genome_prev_gen = population[best_idx].copy()
        history.append(float(fitnesses[best_idx]))
        segment_history.append(segments_per_individual[best_idx])
        env_steps_history.append((gen + 1) * per_gen * bcfg.episode_length)
        print(f"[{bcfg.condition}] gen {gen}/{n_generations} (env_steps={env_steps_history[-1]}): "
              f"best={fitnesses.max():.2f} mean={fitnesses.mean():.2f}")

        population = next_generation(population, fitnesses, bcfg, rng)

    return history, segment_history, env_steps_history
