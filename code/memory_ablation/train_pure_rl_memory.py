# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""pure_rl_memory: identical to ../baldwin/train.py's pure_rl condition
(single persistent PPO lineage, no evolution) -- the ONLY difference is
that the env is wrapped with k-step frame stacking (frame_stack_env.py),
giving the policy short-term history. Reuses make_env/_lifetime_adapt/
make_persistent_state from ../baldwin/train.py unchanged -- ppo.py,
policy.py, lifetime_learning.py need no modification at all, since they
are all obs_dim-agnostic (see frame_stack_env.py docstring)."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "base"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "baldwin"))

import numpy as np
import torch

from policy import MLPPolicy  # noqa: E402  (from ../baldwin)
from baldwin_config import BaldwinConfig  # noqa: E402  (from ../baldwin)
from train import make_env, _lifetime_adapt, make_persistent_state  # noqa: E402  (from ../baldwin)

from frame_stack_env import FrameStackEnv


def run(bcfg: BaldwinConfig, stack_k=4):
    assert bcfg.condition == "pure_rl_memory", bcfg.condition
    rng = np.random.default_rng(bcfg.seed)
    torch.manual_seed(bcfg.seed)

    base_env = make_env(
        bcfg.seed,
        regime_schedule=bcfg.env_regime_schedule,
        fixed_regime=bcfg.env_fixed_regime,
        regime_pool=bcfg.env_regime_pool,
        episode_length=bcfg.episode_length,
    )
    env = FrameStackEnv(base_env, k=stack_k)
    obs_dim = env.observation_space(env.possible_agents[0]).shape[0]
    policy = MLPPolicy(obs_dim, act_dim=2, hidden=bcfg.hidden)
    n_params = policy.num_params()

    history = []
    segment_history = []
    env_steps_history = []

    n_episodes = bcfg.total_env_steps // bcfg.episode_length

    genome = rng.normal(scale=bcfg.init_genome_scale, size=n_params)
    policy.set_flat_params(genome)
    persistent_state = make_persistent_state(policy, bcfg)
    for ep in range(n_episodes):
        last_reward, _, segments = _lifetime_adapt(policy, env, bcfg, 1, persistent_state=persistent_state)
        history.append(last_reward)
        segment_history.append(segments)
        env_steps_history.append((ep + 1) * bcfg.episode_length)
        if ep % 100 == 0 or ep == n_episodes - 1:
            print(f"[pure_rl_memory] episode {ep}/{n_episodes} (env_steps={env_steps_history[-1]}): "
                  f"reward={last_reward:.2f}")

    return history, segment_history, env_steps_history


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--total-env-steps", type=int, default=3000)
    parser.add_argument("--stack-k", type=int, default=4)
    parser.add_argument("--regime-schedule", default="cyclic", choices=["cyclic", "random", "fixed"])
    parser.add_argument("--fixed-regime", default="flee_nearest")
    args = parser.parse_args()

    bcfg = BaldwinConfig(
        condition="pure_rl_memory",
        total_env_steps=args.total_env_steps,
        env_regime_schedule=args.regime_schedule,
        env_fixed_regime=args.fixed_regime,
    )
    run(bcfg, stack_k=args.stack_k)
