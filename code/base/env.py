# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Base predator-prey PettingZoo ParallelEnv with a controlled, exogenous
regime shift applied to the (scripted) prey/co-player strategy.

Predators are the only PettingZoo "agents" (i.e. the population that will be
evolved / learned over, in the later Baldwin-effect stage). Prey are scripted
non-players whose *strategy* changes on a controlled schedule -- this is the
paper's "non-stationary co-player" mechanism, deliberately hidden from the
predators' observations so that adapting to it is the actual learning problem.
"""

import numpy as np
from gymnasium.spaces import Box
from pettingzoo.utils.env import ParallelEnv

from config import PredatorPreyConfig
from prey_policies import RegimeScheduler


class PredatorPreyEnv(ParallelEnv):
    metadata = {"name": "predator_prey_regime_shift_v0", "render_modes": ["human", None]}

    def __init__(self, config: PredatorPreyConfig = None, render_mode=None):
        self.cfg = config or PredatorPreyConfig()
        self.render_mode = render_mode

        self.possible_agents = [f"predator_{i}" for i in range(self.cfg.n_predators)]
        self.agents = list(self.possible_agents)

        obs_dim = 4 + 4 * (self.cfg.n_predators - 1) + 4 * self.cfg.n_prey
        self._obs_dim = obs_dim
        self._observation_spaces = {
            a: Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
            for a in self.possible_agents
        }
        self._action_spaces = {
            a: Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32) for a in self.possible_agents
        }

        self.rng = np.random.default_rng(self.cfg.seed)
        self.scheduler = RegimeScheduler(
            schedule=self.cfg.regime_schedule,
            regime_pool=self.cfg.regime_pool,
            period=self.cfg.regime_period,
            fixed_regime=self.cfg.fixed_regime,
            rng=self.rng,
        )

        self.t = 0
        self.predator_pos = None
        self.predator_vel = None
        self.prey_pos = None
        self.prey_vel = None
        self.capture_events = []  # list of (t, prey_idx, predator_idx) this episode

    # -- PettingZoo API -------------------------------------------------
    def observation_space(self, agent):
        return self._observation_spaces[agent]

    def action_space(self, agent):
        return self._action_spaces[agent]

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.agents = list(self.possible_agents)
        self.t = 0
        self.capture_events = []
        self.scheduler.reset()

        size = self.cfg.world_size
        self.predator_pos = self.rng.uniform(0, size, size=(self.cfg.n_predators, 2))
        self.predator_vel = np.zeros((self.cfg.n_predators, 2))
        self.prey_pos = self.rng.uniform(0, size, size=(self.cfg.n_prey, 2))
        self.prey_vel = np.zeros((self.cfg.n_prey, 2))

        obs = {a: self._obs(i) for i, a in enumerate(self.agents)}
        infos = {a: {"regime": self.scheduler.current_regime} for a in self.agents}
        return obs, infos

    def step(self, actions):
        size = self.cfg.world_size

        # -- predators: apply agent actions --
        for i, a in enumerate(self.possible_agents):
            act = np.clip(np.asarray(actions[a], dtype=np.float64), -1.0, 1.0)
            self.predator_vel[i] = self.predator_vel[i] * self.cfg.damping + act * self.cfg.predator_accel * self.cfg.dt
            self._clip_speed(self.predator_vel, i)
        self.predator_pos, self.predator_vel = self._integrate(self.predator_pos, self.predator_vel)

        # -- prey: apply scripted regime policy --
        for j in range(self.cfg.n_prey):
            act = self.scheduler.act(self.prey_pos[j], self.predator_pos)
            act = np.clip(act, -1.0, 1.0)
            self.prey_vel[j] = self.prey_vel[j] * self.cfg.damping + act * self.cfg.prey_accel * self.cfg.dt
            self._clip_speed(self.prey_vel, j)
        self.prey_pos, self.prey_vel = self._integrate(self.prey_pos, self.prey_vel)

        self.t += 1
        self.scheduler.step(self.t)

        rewards = {a: 0.0 for a in self.possible_agents}
        self._handle_captures(rewards, size)

        truncation = self.t >= self.cfg.max_steps
        obs = {a: self._obs(i) for i, a in enumerate(self.possible_agents)}
        terminations = {a: False for a in self.possible_agents}
        truncations = {a: truncation for a in self.possible_agents}
        infos = {a: {"regime": self.scheduler.current_regime} for a in self.possible_agents}

        if truncation:
            self.agents = []

        return obs, rewards, terminations, truncations, infos

    def render(self):
        if self.render_mode == "human":
            pred = np.array2string(self.predator_pos, precision=2)
            prey = np.array2string(self.prey_pos, precision=2)
            print(f"t={self.t} regime={self.scheduler.current_regime}\n  predators={pred}\n  prey={prey}")

    def close(self):
        pass

    # -- internals --------------------------------------------------------
    def _clip_speed(self, vel, idx):
        speed = np.linalg.norm(vel[idx])
        if speed > self.cfg.max_speed:
            vel[idx] = vel[idx] / speed * self.cfg.max_speed

    def _integrate(self, pos, vel):
        size = self.cfg.world_size
        pos = pos + vel * self.cfg.dt
        # reflect off walls
        for dim in range(2):
            below = pos[:, dim] < 0
            pos[below, dim] = -pos[below, dim]
            vel[below, dim] = np.abs(vel[below, dim])
            above = pos[:, dim] > size
            pos[above, dim] = 2 * size - pos[above, dim]
            vel[above, dim] = -np.abs(vel[above, dim])
        return pos, vel

    def _handle_captures(self, rewards, size):
        for j in range(self.cfg.n_prey):
            dists = np.linalg.norm(self.predator_pos - self.prey_pos[j], axis=1)
            caught_by = np.where(dists < self.cfg.capture_radius)[0]
            if len(caught_by) > 0:
                for i in caught_by:
                    rewards[self.possible_agents[i]] += self.cfg.capture_bonus
                    self.capture_events.append((self.t, j, int(i)))
                self.prey_pos[j] = self.rng.uniform(0, size, size=2)
                self.prey_vel[j] = 0.0
            elif not self.cfg.sparse_reward:
                nearest = dists.min()
                nearest_idx = int(dists.argmin())
                rewards[self.possible_agents[nearest_idx]] += -nearest * self.cfg.dense_shaping_scale

    def _obs(self, self_idx):
        own_pos = self.predator_pos[self_idx]
        own_vel = self.predator_vel[self_idx]
        parts = [own_pos, own_vel]

        for i in range(self.cfg.n_predators):
            if i == self_idx:
                continue
            rel_pos = self.predator_pos[i] - own_pos
            if np.linalg.norm(rel_pos) > self.cfg.obs_radius:
                parts.append(np.zeros(2))
                parts.append(np.zeros(2))
            else:
                parts.append(rel_pos)
                parts.append(self.predator_vel[i] - own_vel)

        for j in range(self.cfg.n_prey):
            rel_pos = self.prey_pos[j] - own_pos
            if np.linalg.norm(rel_pos) > self.cfg.obs_radius:
                parts.append(np.zeros(2))
                parts.append(np.zeros(2))
            else:
                parts.append(rel_pos)
                parts.append(self.prey_vel[j] - own_vel)

        return np.concatenate(parts).astype(np.float32)
