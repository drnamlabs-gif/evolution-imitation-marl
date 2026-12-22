# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Matched controls for the pursuit study.

The published conditions report per-generation BEST fitness, but measure it
differently:
  pure_ec        best of 20 genomes, each scored as the MEAN of 3 episodes,
                 33 generations (3 episodes/genome/generation)
  baldwin(_soc)  best of 20 genomes, each scored by ONE episode (the last of
                 2 lifetime episodes), 50 generations
  pure_rl        ONE lineage, one episode per point -- no best-of-anything
  social_only    best of 20 persistent lineages, one episode each

Two controls remove the asymmetries:
  ec_matched     evolution with no learning, measured exactly like baldwin:
                 2 fixed-weight episodes per genome, fitness = the last one,
                 50 generations. (= baldwin with a learning rate of zero)
  rl_pop         20 independent persistent PPO lineages, no imitation, no
                 selection, measured exactly like social_only (best of 20).

Usage: python fair_controls.py --condition ec_matched --seed 0 --out DIR
"""

import argparse
import csv
import os
import sys

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(REPO, "base"))
sys.path.insert(0, os.path.join(REPO, "baldwin"))

import numpy as np
import torch

torch.set_num_threads(1)

from baldwin_config import BaldwinConfig  # noqa: E402
from evolution import initial_population, next_generation  # noqa: E402
from lifetime_learning import run_episode  # noqa: E402
from policy import MLPPolicy  # noqa: E402
from train import make_env, _lifetime_adapt, make_persistent_state  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=["ec_matched", "rl_pop"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--label", default="cyclic")
    ap.add_argument("--regime-pool", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = BaldwinConfig(condition="baldwin", seed=a.seed, pop_size=20,
                        total_env_steps=int(os.environ.get("BUDGET", 500_000)), n_lifetime_episodes=2)
    pool = tuple(a.regime_pool.split(",")) if a.regime_pool else None
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    env = make_env(a.seed, regime_pool=pool, episode_length=cfg.episode_length)
    obs_dim = env.observation_space(env.possible_agents[0]).shape[0]
    policy = MLPPolicy(obs_dim, act_dim=2, hidden=cfg.hidden)
    n_params = policy.num_params()
    per_gen_steps = cfg.pop_size * cfg.n_lifetime_episodes * cfg.episode_length
    n_gen = cfg.total_env_steps // per_gen_steps

    pop = initial_population(cfg.pop_size, n_params, rng, cfg.init_genome_scale)
    states = None
    if a.condition == "rl_pop":
        states = [make_persistent_state(policy, cfg) for _ in range(cfg.pop_size)]

    rows = []
    for gen in range(n_gen):
        fit = np.zeros(cfg.pop_size)
        for i, g in enumerate(pop):
            policy.set_flat_params(g)
            if a.condition == "ec_matched":
                with torch.no_grad():
                    for _ in range(cfg.n_lifetime_episodes):
                        r = run_episode(env, policy)[3]
                fit[i] = r
            else:
                fit[i], _, _ = _lifetime_adapt(policy, env, cfg, cfg.n_lifetime_episodes,
                                               persistent_state=states[i])
                pop[i] = policy.get_flat_params().numpy()
        rows.append((gen, (gen + 1) * per_gen_steps, float(fit.max()), float(fit.mean())))
        if a.condition == "ec_matched":
            pop = next_generation(pop, fit, cfg, rng)

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.condition}_{a.label}_seed{a.seed}_generations.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "label", "seed", "generation", "env_steps", "best_fitness", "mean_fitness"])
        for gen, st, b, m in rows:
            w.writerow([a.condition, a.label, a.seed, gen, st, b, m])
    print("done", path)


if __name__ == "__main__":
    main()
