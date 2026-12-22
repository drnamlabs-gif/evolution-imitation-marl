# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Second task domain (robustness setting: a task other than pursuit).

EVASION: the learners' objective is INVERTED relative to the main pursuit
domain. Three evaders (the learning/evolving team, same shared-MLP pipeline)
must avoid ONE scripted hunter whose pursuit strategy shifts on the same
controlled, exogenous schedule used in the main domain. This changes

  - the reward structure: avoiding rare negative events (being caught)
    instead of achieving rare positive events (capturing), so fitness is
    bounded above by 0 rather than below;
  - the coordination problem: dispersal/decoy geometry instead of
    encirclement;
  - the agility asymmetry: the hunter is the more agile party (mirroring
    the main domain, where the prey is), so pure flight is insufficient.

API-compatible with base/env.py's PredatorPreyEnv: the six condition
training loops run on it UNCHANGED (only make_env is swapped), which keeps
the cross-domain comparison a pure task manipulation."""

import numpy as np
from gymnasium.spaces import Box
from pettingzoo.utils.env import ParallelEnv

from dataclasses import dataclass, field


@dataclass
class EvasionConfig:
    world_size: float = 4.0
    n_evaders: int = 3
    n_hunters: int = 1

    max_steps: int = 250
    dt: float = 0.1
    damping: float = 0.9
    max_speed: float = 1.5
    evader_accel: float = 1.0
    hunter_accel: float = 1.3  # hunter is the more agile party, mirroring the
    # main domain's prey_accel > predator_accel asymmetry; else evasion is trivial

    capture_radius: float = 0.15
    obs_radius: float = 4.0  # fully observable, as in the main domain

    capture_penalty: float = 10.0  # subtracted from the caught evader's reward

    regime_schedule: str = "cyclic"  # "cyclic" | "random" | "fixed"
    regime_period: int = 50
    fixed_regime: str = "chase_nearest"
    regime_pool: tuple = field(
        default_factory=lambda: (
            "chase_nearest",
            "random_walk",
            "chase_centroid",
            "intercept",
            "freeze",
        )
    )

    seed: int = 0


# -- scripted hunter strategies (mirror structure of base/prey_policies.py) --

def chase_nearest(hunter_pos, evader_pos, evader_vel, rng):
    """Accelerate directly toward the nearest evader."""
    deltas = evader_pos - hunter_pos[None, :]
    dists = np.linalg.norm(deltas, axis=1)
    target = deltas[np.argmin(dists)]
    norm = np.linalg.norm(target)
    if norm < 1e-6:
        return rng.uniform(-1, 1, size=2)
    return target / norm


def chase_centroid(hunter_pos, evader_pos, evader_vel, rng):
    """Accelerate toward the centroid of all evaders."""
    delta = evader_pos.mean(axis=0) - hunter_pos
    norm = np.linalg.norm(delta)
    if norm < 1e-6:
        return rng.uniform(-1, 1, size=2)
    return delta / norm


def intercept(hunter_pos, evader_pos, evader_vel, rng, lead=0.5):
    """Lead pursuit: chase the nearest evader's PREDICTED position
    (position + velocity * lead seconds) -- a qualitatively different threat
    than pure tail-chasing, punishing straight-line flight."""
    deltas = evader_pos - hunter_pos[None, :]
    dists = np.linalg.norm(deltas, axis=1)
    j = int(np.argmin(dists))
    predicted = evader_pos[j] + evader_vel[j] * lead
    target = predicted - hunter_pos
    norm = np.linalg.norm(target)
    if norm < 1e-6:
        return rng.uniform(-1, 1, size=2)
    return target / norm


def random_walk(hunter_pos, evader_pos, evader_vel, rng):
    """Ignore evaders entirely; accelerate in a random direction."""
    direction = rng.uniform(-1, 1, size=2)
    norm = np.linalg.norm(direction)
    return direction / norm if norm > 1e-6 else np.zeros(2)


def freeze(hunter_pos, evader_pos, evader_vel, rng):
    """Degenerate baseline regime: hunter does not move."""
    return np.zeros(2)


HUNTER_STRATEGIES = {
    "chase_nearest": chase_nearest,
    "chase_centroid": chase_centroid,
    "intercept": intercept,
    "random_walk": random_walk,
    "freeze": freeze,
}


class HunterScheduler:
    """Same scheduling semantics as base/prey_policies.RegimeScheduler
    ("fixed" | "cyclic" | "random"), applied to the hunter's strategy."""

    def __init__(self, schedule, regime_pool, period, fixed_regime, rng):
        if schedule not in ("fixed", "cyclic", "random"):
            raise ValueError(f"unknown regime_schedule: {schedule}")
        self.schedule = schedule
        self.regime_pool = list(regime_pool)
        self.period = period
        self.rng = rng

        if schedule == "fixed":
            if fixed_regime not in HUNTER_STRATEGIES:
                raise ValueError(f"unknown fixed_regime: {fixed_regime}")
            self.current_regime = fixed_regime
        else:
            self.current_regime = self.regime_pool[0]
        self._cursor = 0
        self.shift_history = [(0, self.current_regime)]

    def step(self, t):
        if self.schedule == "fixed":
            return
        if t > 0 and t % self.period == 0:
            if self.schedule == "cyclic":
                self._cursor = (self._cursor + 1) % len(self.regime_pool)
                self.current_regime = self.regime_pool[self._cursor]
            elif self.schedule == "random":
                choices = [r for r in self.regime_pool if r != self.current_regime]
                self.current_regime = self.rng.choice(choices)
            self.shift_history.append((t, self.current_regime))

    def act(self, hunter_pos, evader_pos, evader_vel):
        return HUNTER_STRATEGIES[self.current_regime](hunter_pos, evader_pos, evader_vel, self.rng)

    def reset(self):
        if self.schedule == "fixed":
            return
        self._cursor = 0
        self.current_regime = self.regime_pool[0]
        self.shift_history = [(0, self.current_regime)]


class EvasionEnv(ParallelEnv):
    metadata = {"name": "evasion_regime_shift_v0", "render_modes": ["human", None]}

    def __init__(self, config: EvasionConfig = None, render_mode=None):
        self.cfg = config or EvasionConfig()
        self.render_mode = render_mode

        self.possible_agents = [f"evader_{i}" for i in range(self.cfg.n_evaders)]
        self.agents = list(self.possible_agents)

        obs_dim = 4 + 4 * (self.cfg.n_evaders - 1) + 4 * self.cfg.n_hunters
        self._obs_dim = obs_dim
        self._observation_spaces = {
            a: Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
            for a in self.possible_agents
        }
        self._action_spaces = {
            a: Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32) for a in self.possible_agents
        }

        self.rng = np.random.default_rng(self.cfg.seed)
        self.scheduler = HunterScheduler(
            schedule=self.cfg.regime_schedule,
            regime_pool=self.cfg.regime_pool,
            period=self.cfg.regime_period,
            fixed_regime=self.cfg.fixed_regime,
            rng=self.rng,
        )

        self.t = 0
        self.evader_pos = None
        self.evader_vel = None
        self.hunter_pos = None
        self.hunter_vel = None
        self.capture_events = []  # list of (t, evader_idx, hunter_idx) this episode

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
        self.evader_pos = self.rng.uniform(0, size, size=(self.cfg.n_evaders, 2))
        self.evader_vel = np.zeros((self.cfg.n_evaders, 2))
        self.hunter_pos = self.rng.uniform(0, size, size=(self.cfg.n_hunters, 2))
        self.hunter_vel = np.zeros((self.cfg.n_hunters, 2))

        obs = {a: self._obs(i) for i, a in enumerate(self.agents)}
        infos = {a: {"regime": self.scheduler.current_regime} for a in self.agents}
        return obs, infos

    def step(self, actions):
        size = self.cfg.world_size

        # -- evaders: apply agent actions --
        for i, a in enumerate(self.possible_agents):
            act = np.clip(np.asarray(actions[a], dtype=np.float64), -1.0, 1.0)
            self.evader_vel[i] = self.evader_vel[i] * self.cfg.damping + act * self.cfg.evader_accel * self.cfg.dt
            self._clip_speed(self.evader_vel, i)
        self.evader_pos, self.evader_vel = self._integrate(self.evader_pos, self.evader_vel)

        # -- hunter: apply scripted regime policy --
        for h in range(self.cfg.n_hunters):
            act = self.scheduler.act(self.hunter_pos[h], self.evader_pos, self.evader_vel)
            act = np.clip(act, -1.0, 1.0)
            self.hunter_vel[h] = self.hunter_vel[h] * self.cfg.damping + act * self.cfg.hunter_accel * self.cfg.dt
            self._clip_speed(self.hunter_vel, h)
        self.hunter_pos, self.hunter_vel = self._integrate(self.hunter_pos, self.hunter_vel)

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
            ev = np.array2string(self.evader_pos, precision=2)
            hu = np.array2string(self.hunter_pos, precision=2)
            print(f"t={self.t} regime={self.scheduler.current_regime}\n  evaders={ev}\n  hunter={hu}")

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
        for dim in range(2):
            below = pos[:, dim] < 0
            pos[below, dim] = -pos[below, dim]
            vel[below, dim] = np.abs(vel[below, dim])
            above = pos[:, dim] > size
            pos[above, dim] = 2 * size - pos[above, dim]
            vel[above, dim] = -np.abs(vel[above, dim])
        return pos, vel

    def _handle_captures(self, rewards, size):
        for h in range(self.cfg.n_hunters):
            dists = np.linalg.norm(self.evader_pos - self.hunter_pos[h], axis=1)
            caught = np.where(dists < self.cfg.capture_radius)[0]
            for i in caught:
                rewards[self.possible_agents[i]] -= self.cfg.capture_penalty
                self.capture_events.append((self.t, int(i), h))
                self.evader_pos[i] = self.rng.uniform(0, size, size=2)
                self.evader_vel[i] = 0.0

    def _obs(self, self_idx):
        own_pos = self.evader_pos[self_idx]
        own_vel = self.evader_vel[self_idx]
        parts = [own_pos, own_vel]

        for i in range(self.cfg.n_evaders):
            if i == self_idx:
                continue
            rel_pos = self.evader_pos[i] - own_pos
            if np.linalg.norm(rel_pos) > self.cfg.obs_radius:
                parts.append(np.zeros(2))
                parts.append(np.zeros(2))
            else:
                parts.append(rel_pos)
                parts.append(self.evader_vel[i] - own_vel)

        for h in range(self.cfg.n_hunters):
            rel_pos = self.hunter_pos[h] - own_pos
            if np.linalg.norm(rel_pos) > self.cfg.obs_radius:
                parts.append(np.zeros(2))
                parts.append(np.zeros(2))
            else:
                parts.append(rel_pos)
                parts.append(self.hunter_vel[h] - own_vel)

        return np.concatenate(parts).astype(np.float32)
