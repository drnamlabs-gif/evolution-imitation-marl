# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Wraps ../base/PredatorPreyEnv with k-step observation stacking, so a
plain MLPPolicy gets short-term history (velocity-of-velocity / "jitter"
cues) without needing a recurrent network or any change to ppo.py,
policy.py, evolution.py, or lifetime_learning.py -- those are all
obs_dim-agnostic, so this is purely an env-level change.

Why this test exists: ../base/prey_policies.py's `erratic` regime is
flee_nearest's direction plus heavy noise -- at a SINGLE instant it can
look just like `random_walk`'s noise, genuinely ambiguous to a memoryless
policy. Over several frames, `erratic` shows a bias correlated with
predator position that `random_walk` never does. If pure_rl's large
underperformance vs pure_ec (see ../social_only/analyze_2x2.py) is partly
because the task has genuine partial observability that a reactive policy
can't resolve, giving pure_rl a short history should narrow that gap. If
it doesn't, that's further evidence evolution's advantage here is mostly
about being a more sample-efficient optimizer under sparse reward (see
discussion log), not about exploiting hidden temporal structure RL can't."""

import numpy as np
from gymnasium.spaces import Box


class FrameStackEnv:
    def __init__(self, base_env, k=4):
        self.base_env = base_env
        self.k = k
        self.possible_agents = list(base_env.possible_agents)
        single_dim = base_env.observation_space(self.possible_agents[0]).shape[0]
        self._observation_spaces = {
            a: Box(low=-np.inf, high=np.inf, shape=(single_dim * k,), dtype=np.float32)
            for a in self.possible_agents
        }
        self._history = {a: [] for a in self.possible_agents}

    @property
    def agents(self):
        return self.base_env.agents

    def observation_space(self, agent):
        return self._observation_spaces[agent]

    def action_space(self, agent):
        return self.base_env.action_space(agent)

    def reset(self, seed=None, options=None):
        obs, infos = self.base_env.reset(seed=seed, options=options)
        for a in self.possible_agents:
            self._history[a] = [obs[a]] * self.k
        stacked = {a: np.concatenate(self._history[a]).astype(np.float32) for a in self.possible_agents}
        return stacked, infos

    def step(self, actions):
        obs, rewards, terms, truncs, infos = self.base_env.step(actions)
        stacked = {}
        for a in self.base_env.possible_agents:
            if a in obs:
                hist = self._history[a]
                hist.append(obs[a])
                if len(hist) > self.k:
                    hist.pop(0)
                stacked[a] = np.concatenate(hist).astype(np.float32)
        return stacked, rewards, terms, truncs, infos
