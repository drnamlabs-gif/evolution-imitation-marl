# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Co-learning prey variant: the opponent is itself a learning agent
instead of a scripted, rule-based prey.

The scripted RegimeScheduler is REMOVED. The prey is itself a learning
agent: its own MLP policy + critic + Adam optimizers (the same PPO-lite
machinery the predators use), updated at the end of EVERY episode, and
persisting across the entire run. The non-stationarity the predators face
is therefore ENDOGENOUS: the prey's strategy drifts because it is learning
against them. Both sides learn;
the game is two-sided.

Prey reward: +distance-to-nearest-predator shaping each step (flee), minus
the capture penalty when caught -- the zero-sum mirror of the predators'
sparse capture bonus, with mild shaping so the prey's single lineage gets a
usable gradient from episode one.

API-compatible with base/env.py's PredatorPreyEnv, so all six published
condition training loops run UNCHANGED (only make_env is swapped)."""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "base"))
sys.path.insert(0, os.path.join(_HERE, "..", "baldwin"))

import numpy as np
import torch

from config import PredatorPreyConfig  # noqa: E402  (../base)
from env import PredatorPreyEnv  # noqa: E402  (../base)
from policy import MLPPolicy  # noqa: E402  (../baldwin)
from ppo import ValueNet, compute_gae  # noqa: E402  (../baldwin)

PREY_LR = 3e-4          # same stable PPO default as the predators
PREY_GAMMA = 0.99
PREY_GAE_LAMBDA = 0.95
PREY_PPO_EPOCHS = 4
PREY_PPO_MINIBATCH = 64
PREY_PPO_CLIP = 0.2
PREY_ENTROPY_COEF = 0.01
PREY_SHAPING_SCALE = 0.05  # per-step reward = nearest-predator distance * this


class CoLearnPreyEnv(PredatorPreyEnv):
    """PredatorPreyEnv with the scripted prey replaced by a persistent,
    continuously learning PPO prey (single lineage for the whole run)."""

    def __init__(self, config: PredatorPreyConfig = None, render_mode=None):
        super().__init__(config, render_mode)
        assert self.cfg.n_prey == 1, "co-learning prey implemented for n_prey=1"

        torch.manual_seed(self.cfg.seed + 101)
        prey_obs_dim = 4 + 4 * self.cfg.n_predators
        self.prey_policy = MLPPolicy(prey_obs_dim, act_dim=2, hidden=32)
        self.prey_value = ValueNet(prey_obs_dim, hidden=32)
        self.prey_policy_opt = torch.optim.Adam(self.prey_policy.parameters(), lr=PREY_LR)
        self.prey_value_opt = torch.optim.Adam(self.prey_value.parameters(), lr=PREY_LR)
        self._prey_buf = None
        self.prey_episode_rewards = []  # per-episode prey return, for diagnostics

    # -- prey machinery ---------------------------------------------------
    def _prey_obs(self):
        own_pos = self.prey_pos[0]
        own_vel = self.prey_vel[0]
        parts = [own_pos, own_vel]
        for i in range(self.cfg.n_predators):
            parts.append(self.predator_pos[i] - own_pos)
            parts.append(self.predator_vel[i] - own_vel)
        return torch.as_tensor(np.concatenate(parts), dtype=torch.float32)

    def _prey_update(self):
        # Callers with no inner loop (pure_ec's fixed-weight evaluation,
        # evo_imitation_only's imitation-reward rollouts) step the env inside
        # a torch.no_grad() context; the prey's own learning must still build
        # a graph, so force grad mode locally.
        with torch.enable_grad():
            self._prey_update_inner()

    def _prey_update_inner(self):
        buf = self._prey_buf
        if buf is None or len(buf["rew"]) == 0:
            return
        obs = torch.stack(buf["obs"])
        raw = torch.stack(buf["raw"])
        old_logp = torch.stack(buf["logp"])
        values = torch.stack(buf["val"] + [buf["val"][-1]])  # bootstrap, same
        # fixed-horizon-truncation convention as the predators' PPO
        rewards = torch.tensor(buf["rew"], dtype=torch.float32)
        adv, ret = compute_gae(rewards, values, PREY_GAMMA, PREY_GAE_LAMBDA)
        self.prey_episode_rewards.append(float(rewards.sum()))

        n = obs.shape[0]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8) if adv.numel() > 1 else adv
        for _ in range(PREY_PPO_EPOCHS):
            perm = torch.randperm(n)
            for start in range(0, n, PREY_PPO_MINIBATCH):
                idx = perm[start : start + PREY_PPO_MINIBATCH]
                new_logp, entropy = self.prey_policy.evaluate_actions(obs[idx], raw[idx])
                ratio = torch.exp(new_logp - old_logp[idx])
                surr1 = ratio * adv[idx]
                surr2 = torch.clamp(ratio, 1 - PREY_PPO_CLIP, 1 + PREY_PPO_CLIP) * adv[idx]
                policy_loss = -torch.min(surr1, surr2).mean() - PREY_ENTROPY_COEF * entropy.mean()
                self.prey_policy_opt.zero_grad()
                policy_loss.backward()
                self.prey_policy_opt.step()

                value_pred = self.prey_value(obs[idx])
                value_loss = ((value_pred - ret[idx]) ** 2).mean()
                self.prey_value_opt.zero_grad()
                value_loss.backward()
                self.prey_value_opt.step()

    # -- PettingZoo API overrides ------------------------------------------
    def reset(self, seed=None, options=None):
        # NOTE: prey policy/critic/optimizers are deliberately NOT reset --
        # the prey is one continuous learning lineage for the whole run.
        obs, infos = super().reset(seed=seed, options=options)
        self._prey_buf = {"obs": [], "raw": [], "logp": [], "val": [], "rew": []}
        infos = {a: {"regime": "prey_colearn"} for a in self.possible_agents}
        return obs, infos

    def step(self, actions):
        size = self.cfg.world_size

        # -- predators: apply agent actions (same as base env) --
        for i, a in enumerate(self.possible_agents):
            act = np.clip(np.asarray(actions[a], dtype=np.float64), -1.0, 1.0)
            self.predator_vel[i] = self.predator_vel[i] * self.cfg.damping + act * self.cfg.predator_accel * self.cfg.dt
            self._clip_speed(self.predator_vel, i)
        self.predator_pos, self.predator_vel = self._integrate(self.predator_pos, self.predator_vel)

        # -- prey: LEARNED action instead of the scripted scheduler --
        p_obs = self._prey_obs()
        with torch.no_grad():
            p_action, p_logp, p_raw = self.prey_policy.act(p_obs)
            p_value = self.prey_value(p_obs)
        act = np.clip(p_action.numpy(), -1.0, 1.0)
        self.prey_vel[0] = self.prey_vel[0] * self.cfg.damping + act * self.cfg.prey_accel * self.cfg.dt
        self._clip_speed(self.prey_vel, 0)
        self.prey_pos, self.prey_vel = self._integrate(self.prey_pos, self.prey_vel)

        self.t += 1

        rewards = {a: 0.0 for a in self.possible_agents}
        n_captures_before = len(self.capture_events)
        self._handle_captures(rewards, size)
        captured = len(self.capture_events) > n_captures_before

        # prey reward: flee shaping minus capture penalty (zero-sum mirror)
        dists = np.linalg.norm(self.predator_pos - self.prey_pos[0], axis=1)
        prey_reward = float(dists.min()) * PREY_SHAPING_SCALE
        if captured:
            prey_reward -= self.cfg.capture_bonus
        self._prey_buf["obs"].append(p_obs)
        self._prey_buf["raw"].append(p_raw)
        self._prey_buf["logp"].append(p_logp)
        self._prey_buf["val"].append(p_value)
        self._prey_buf["rew"].append(prey_reward)

        truncation = self.t >= self.cfg.max_steps
        obs = {a: self._obs(i) for i, a in enumerate(self.possible_agents)}
        terminations = {a: False for a in self.possible_agents}
        truncations = {a: truncation for a in self.possible_agents}
        infos = {a: {"regime": "prey_colearn"} for a in self.possible_agents}

        if truncation:
            self._prey_update()  # the prey learns at the end of every episode
            self.agents = []

        return obs, rewards, terminations, truncations, infos
