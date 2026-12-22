# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
from dataclasses import dataclass, field


@dataclass
class PredatorPreyConfig:
    world_size: float = 4.0
    n_predators: int = 3
    n_prey: int = 1

    max_steps: int = 200
    dt: float = 0.1
    damping: float = 0.9
    max_speed: float = 1.5
    predator_accel: float = 1.0
    prey_accel: float = 1.3  # prey is slightly more agile than predators, else task is trivial

    capture_radius: float = 0.15
    obs_radius: float = 4.0  # >= world_size*sqrt(2) means fully observable

    sparse_reward: bool = True
    capture_bonus: float = 10.0
    dense_shaping_scale: float = 0.1  # only used if sparse_reward is False

    # non-stationary co-player (prey) regime shift
    regime_schedule: str = "cyclic"  # "cyclic" | "random" | "fixed"
    regime_period: int = 50  # steps between shifts
    fixed_regime: str = "flee_nearest"  # used only when regime_schedule == "fixed"
    regime_pool: tuple = field(
        default_factory=lambda: (
            "flee_nearest",
            "random_walk",
            "flee_centroid",
            "erratic",
            "freeze",
        )
    )

    seed: int = 0
