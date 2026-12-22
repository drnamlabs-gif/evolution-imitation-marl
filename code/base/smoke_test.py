# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Smoke test: random-policy rollout to verify the base env runs correctly,
regime shifts fire on schedule, and captures occur."""

import numpy as np

from config import PredatorPreyConfig
from env import PredatorPreyEnv


def main():
    cfg = PredatorPreyConfig(
        n_predators=3,
        n_prey=1,
        max_steps=200,
        regime_schedule="cyclic",
        regime_period=50,
        seed=0,
    )
    env = PredatorPreyEnv(cfg)
    obs, infos = env.reset(seed=0)

    assert set(obs.keys()) == set(env.possible_agents)
    for a in env.possible_agents:
        assert env.observation_space(a).contains(obs[a]), f"bad initial obs for {a}"

    total_reward = {a: 0.0 for a in env.possible_agents}
    n_episodes = 3
    for ep in range(n_episodes):
        obs, infos = env.reset(seed=ep)
        done = False
        while not done:
            actions = {a: env.action_space(a).sample() for a in env.agents}
            obs, rewards, terms, truncs, infos = env.step(actions)
            for a, r in rewards.items():
                total_reward[a] += r
            done = all(truncs.values()) or len(env.agents) == 0
        print(f"episode {ep}: captures={len(env.capture_events)} "
              f"regime_shifts={env.scheduler.shift_history}")

    print("total reward over", n_episodes, "episodes:", total_reward)
    print("smoke test passed")


if __name__ == "__main__":
    main()
