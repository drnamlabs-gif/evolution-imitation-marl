# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Main training loop: 4 conditions over the base predator-prey env.

  pure_rl        -- lifetime learning only, no evolution (Lamarckian by
                     necessity: there's nothing else to carry weights across
                     generations, so the adapted weights persist).
  pure_ec        -- evolution only: fitness = fixed-weight rollout, no
                     in-lifetime gradient updates.
  baldwin        -- evolution (on pre-learning genome) + in-lifetime
                     REINFORCE learning (non-Lamarckian: only the pre-learning
                     genome is selected/mutated/inherited).
  baldwin_social -- baldwin + success-based social learning during lifetime.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "base"))

import numpy as np
import torch

from config import PredatorPreyConfig  # noqa: E402  (from ../base)
from env import PredatorPreyEnv  # noqa: E402  (from ../base)

from baldwin_config import BaldwinConfig
from evolution import initial_population, next_generation
from lifetime_learning import evaluate_fixed, lifetime_adapt, make_reinforce_state
from ppo import lifetime_adapt_ppo, make_ppo_state
from policy import MLPPolicy


def _lifetime_adapt(policy, env, cfg, n_episodes, social_target=None, rng=None, persistent_state=None):
    """Dispatch to PPO (default, used for reported results) or REINFORCE
    (ablation), per cfg.algo. `persistent_state`, if given, is reused instead
    of creating a fresh critic/optimizer -- REQUIRED for pure_rl (a single
    continuous lineage) to avoid silently resetting Adam momentum (and the
    PPO critic) every episode; must be None for baldwin/baldwin_social,
    where a fresh critic/optimizer per genome is intentional."""
    if cfg.algo == "ppo":
        return lifetime_adapt_ppo(policy, env, cfg, n_episodes, social_target=social_target, rng=rng,
                                   ppo_state=persistent_state)
    elif cfg.algo == "reinforce":
        return lifetime_adapt(policy, env, cfg, n_episodes, social_target=social_target, rng=rng,
                               optimizer=persistent_state)
    raise ValueError(f"unknown algo: {cfg.algo}")


def make_persistent_state(policy, cfg):
    """State to reuse across pure_rl's entire training run (see
    _lifetime_adapt's docstring)."""
    if cfg.algo == "ppo":
        return make_ppo_state(policy, cfg)
    elif cfg.algo == "reinforce":
        return make_reinforce_state(policy, cfg)
    raise ValueError(f"unknown algo: {cfg.algo}")


def make_env(seed, regime_schedule="cyclic", fixed_regime="flee_nearest", regime_pool=None, episode_length=250,
             regime_period=50):
    kwargs = dict(
        n_predators=3,
        n_prey=1,
        max_steps=episode_length,  # 5 regimes x 50 steps each -> every regime in regime_pool gets one full segment
        regime_schedule=regime_schedule,
        fixed_regime=fixed_regime,
        regime_period=regime_period,
        seed=seed,
    )
    if regime_pool is not None:
        kwargs["regime_pool"] = tuple(regime_pool)
    cfg = PredatorPreyConfig(**kwargs)
    return PredatorPreyEnv(cfg)


def episodes_per_generation(bcfg: BaldwinConfig):
    """How many episodes ONE generation costs, for evolutionary conditions.
    pure_ec evaluates each genome with fixed weights (n_eval_episodes);
    baldwin/baldwin_social additionally spend lifetime-learning episodes."""
    per_individual = bcfg.n_eval_episodes if bcfg.condition == "pure_ec" else bcfg.n_lifetime_episodes
    return bcfg.pop_size * per_individual


def derive_schedule(bcfg: BaldwinConfig):
    """Derive how many generations (evolutionary conditions) or episodes
    (pure_rl) to run from the SHARED total_env_steps budget, so every
    condition consumes exactly the same total environment interaction --
    "generation" and "episode" are different units and must not be compared
    or equalized directly (see literature_review.md / discussion log)."""
    if bcfg.condition == "pure_rl":
        n_episodes = bcfg.total_env_steps // bcfg.episode_length
        return {"n_episodes": n_episodes}
    per_gen = episodes_per_generation(bcfg)
    n_generations = bcfg.total_env_steps // (per_gen * bcfg.episode_length)
    return {"n_generations": n_generations}


def run(bcfg: BaldwinConfig):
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
    segment_history = []  # per generation/episode: (regime, reward) list for the best individual
    env_steps_history = []  # cumulative env steps consumed -- the fair, shared x-axis across conditions

    schedule = derive_schedule(bcfg)

    if bcfg.condition == "pure_rl":
        n_episodes = schedule["n_episodes"]
        genome = rng.normal(scale=bcfg.init_genome_scale, size=n_params)
        policy.set_flat_params(genome)
        # ONE persistent critic/optimizer for the whole run -- pure_rl is a
        # single continuous lineage, so its learning state must accumulate
        # across episodes, not reset every call (see _lifetime_adapt docstring).
        persistent_state = make_persistent_state(policy, bcfg)
        for ep in range(n_episodes):
            last_reward, _, segments = _lifetime_adapt(policy, env, bcfg, 1, persistent_state=persistent_state)
            history.append(last_reward)
            segment_history.append(segments)
            env_steps_history.append((ep + 1) * bcfg.episode_length)
            if ep % 10 == 0 or ep == n_episodes - 1:
                print(f"[pure_rl] episode {ep}/{n_episodes} (env_steps={env_steps_history[-1]}): reward={last_reward:.2f}")
        return history, segment_history, env_steps_history

    n_generations = schedule["n_generations"]
    per_gen = episodes_per_generation(bcfg)
    population = initial_population(bcfg.pop_size, n_params, rng, bcfg.init_genome_scale)
    best_genome_prev_gen = None

    for gen in range(n_generations):
        fitnesses = np.zeros(bcfg.pop_size)
        segments_per_individual = [None] * bcfg.pop_size
        for i, genome in enumerate(population):
            policy.set_flat_params(genome)

            if bcfg.condition == "pure_ec":
                fitnesses[i], segments_per_individual[i] = evaluate_fixed(policy, env, bcfg.n_eval_episodes)
            elif bcfg.condition == "baldwin":
                fitnesses[i], _, segments_per_individual[i] = _lifetime_adapt(
                    policy, env, bcfg, bcfg.n_lifetime_episodes
                )
            elif bcfg.condition == "baldwin_social":
                target = (
                    torch.as_tensor(best_genome_prev_gen, dtype=torch.float32)
                    if best_genome_prev_gen is not None
                    else None
                )
                fitnesses[i], _, segments_per_individual[i] = _lifetime_adapt(
                    policy, env, bcfg, bcfg.n_lifetime_episodes, social_target=target, rng=rng
                )
            else:
                raise ValueError(f"unknown condition: {bcfg.condition}")
            # genome (pre-learning) is untouched here regardless of in-lifetime updates above

        best_idx = int(np.argmax(fitnesses))
        best_genome_prev_gen = population[best_idx].copy()
        history.append(float(fitnesses[best_idx]))
        segment_history.append(segments_per_individual[best_idx])
        env_steps_history.append((gen + 1) * per_gen * bcfg.episode_length)
        print(f"[{bcfg.condition}] gen {gen}/{n_generations} (env_steps={env_steps_history[-1]}): "
              f"best={fitnesses.max():.2f} mean={fitnesses.mean():.2f}")

        population = next_generation(population, fitnesses, bcfg, rng)

    return history, segment_history, env_steps_history


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--condition", default="baldwin", choices=["pure_rl", "pure_ec", "baldwin", "baldwin_social"]
    )
    parser.add_argument("--pop-size", type=int, default=6)
    parser.add_argument("--total-env-steps", type=int, default=3000)
    parser.add_argument("--lifetime-episodes", type=int, default=2)
    parser.add_argument("--algo", default="ppo", choices=["ppo", "reinforce"])
    parser.add_argument("--regime-schedule", default="cyclic", choices=["cyclic", "random", "fixed"])
    parser.add_argument("--fixed-regime", default="flee_nearest")
    args = parser.parse_args()

    bcfg = BaldwinConfig(
        condition=args.condition,
        pop_size=args.pop_size,
        total_env_steps=args.total_env_steps,
        n_lifetime_episodes=args.lifetime_episodes,
        algo=args.algo,
        env_regime_schedule=args.regime_schedule,
        env_fixed_regime=args.fixed_regime,
    )
    run(bcfg)
