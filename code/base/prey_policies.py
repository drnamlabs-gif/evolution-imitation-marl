# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Scripted prey strategies and the regime scheduler that switches between them.

The regime scheduler is the paper's core novel testbed ingredient: it applies a
*controlled, exogenous* non-stationarity to the co-player (prey) strategy, as
opposed to the endogenous population/resource cycles used in prior predator-prey
+ evolution testbeds (e.g. PredPreyGrass). Predators never observe the regime
label directly -- they must infer/adapt to it from behavior.
"""

import numpy as np


def flee_nearest(prey_pos, predator_positions, rng):
    """Accelerate directly away from the nearest predator."""
    deltas = prey_pos[None, :] - predator_positions
    dists = np.linalg.norm(deltas, axis=1)
    nearest = deltas[np.argmin(dists)]
    norm = np.linalg.norm(nearest)
    if norm < 1e-6:
        return rng.uniform(-1, 1, size=2)
    return nearest / norm


def flee_centroid(prey_pos, predator_positions, rng):
    """Accelerate away from the centroid of all predators."""
    centroid = predator_positions.mean(axis=0)
    delta = prey_pos - centroid
    norm = np.linalg.norm(delta)
    if norm < 1e-6:
        return rng.uniform(-1, 1, size=2)
    return delta / norm


def random_walk(prey_pos, predator_positions, rng):
    """Ignore predators entirely; accelerate in a random direction."""
    direction = rng.uniform(-1, 1, size=2)
    norm = np.linalg.norm(direction)
    return direction / norm if norm > 1e-6 else np.zeros(2)


def erratic(prey_pos, predator_positions, rng):
    """Flee the nearest predator but with heavy directional noise (jinking)."""
    base = flee_nearest(prey_pos, predator_positions, rng)
    noise = rng.normal(scale=0.8, size=2)
    combined = base + noise
    norm = np.linalg.norm(combined)
    return combined / norm if norm > 1e-6 else base


def freeze(prey_pos, predator_positions, rng):
    """Degenerate baseline regime: prey does not move."""
    return np.zeros(2)


STRATEGIES = {
    "flee_nearest": flee_nearest,
    "flee_centroid": flee_centroid,
    "random_walk": random_walk,
    "erratic": erratic,
    "freeze": freeze,
}


class RegimeScheduler:
    """Controls which scripted prey strategy is active, and when it shifts.

    schedule modes:
      - "fixed":  never shifts, always uses `fixed_regime`.
      - "cyclic": round-robins through `regime_pool` in order every `period` steps.
      - "random": picks uniformly at random from `regime_pool` (excluding the
                   current regime) every `period` steps.
    """

    def __init__(self, schedule, regime_pool, period, fixed_regime, rng):
        if schedule not in ("fixed", "cyclic", "random"):
            raise ValueError(f"unknown regime_schedule: {schedule}")
        self.schedule = schedule
        self.regime_pool = list(regime_pool)
        self.period = period
        self.rng = rng

        if schedule == "fixed":
            if fixed_regime not in STRATEGIES:
                raise ValueError(f"unknown fixed_regime: {fixed_regime}")
            self._cursor = self.regime_pool.index(fixed_regime) if fixed_regime in self.regime_pool else 0
            self.current_regime = fixed_regime
        else:
            self._cursor = 0
            self.current_regime = self.regime_pool[0]

        self.shift_history = [(0, self.current_regime)]

    def step(self, t):
        """Advance scheduler clock; update `self.current_regime` if a shift is due."""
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

    def act(self, prey_pos, predator_positions):
        return STRATEGIES[self.current_regime](prey_pos, predator_positions, self.rng)

    def reset(self):
        if self.schedule == "fixed":
            return
        self._cursor = 0
        self.current_regime = self.regime_pool[0]
        self.shift_history = [(0, self.current_regime)]
