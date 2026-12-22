# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
from dataclasses import dataclass


@dataclass
class BaldwinConfig:
    condition: str = "baldwin"  # "pure_rl" | "pure_ec" | "baldwin" | "baldwin_social"

    # Shared compute budget, in TOTAL ENVIRONMENT STEPS, across ALL
    # conditions -- the only fair basis for comparison, since "generation"
    # (evolutionary conditions) and "episode" (pure_rl) are different units.
    # n_generations for pure_ec/baldwin/baldwin_social and n_episodes for
    # pure_rl are BOTH derived from this same budget in train.py, so every
    # condition consumes exactly the same total env-step budget.
    total_env_steps: int = 500_000
    episode_length: int = 250  # must match code/base env's max_steps

    pop_size: int = 16
    n_elite: int = 2
    tournament_k: int = 3
    mutation_sigma: float = 0.05
    init_genome_scale: float = 0.5

    # lifetime learning: "ppo" (default, used for reported results) or
    # "reinforce" (kept as an ablation -- see lifetime_learning.py)
    algo: str = "ppo"
    n_lifetime_episodes: int = 3
    lifetime_lr: float = 3e-4  # standard PPO default; 3e-3 (10x higher) caused
    # pure_rl to destabilize/degrade over sustained training (verified: at
    # 3e-3 reward declines steadily over 400 episodes even with NO regime
    # shift at all; at 3e-4 it does not) -- evolutionary conditions were
    # largely shielded from this because each genome only gets k lifetime
    # episodes before selection filters out bad outcomes, but pure_rl's
    # single persisting lineage compounds the instability indefinitely.
    gamma: float = 0.99

    # PPO-specific (used when algo == "ppo")
    gae_lambda: float = 0.95
    ppo_epochs: int = 4
    ppo_minibatch: int = 64
    ppo_clip: float = 0.2
    ppo_entropy_coef: float = 0.01
    ppo_vf_coef: float = 0.5

    # social learning (baldwin_social only): an auxiliary imitation loss
    # (DQfD/Self-Imitation-Learning/DAPG-style) added to the SAME PPO loss,
    # pulling the policy's action distribution toward the best-known
    # performer's (previous generation's) action at the same observations --
    # NOT a separate weight-blend step. `social_coef` weights this term
    # relative to the standard PPO policy loss. See literature_review.md
    # Section 2.6 (Heyes: same mechanism, socially-biased input, not a
    # distinct learning algorithm).
    social_coef: float = 0.5

    # evaluation-only (pure_ec, and the final eval of pure_rl/baldwin*)
    n_eval_episodes: int = 3

    hidden: int = 32
    seed: int = 0

    # environment regime control: "cyclic" (the non-stationary co-player
    # manipulation used for the main results) or "fixed" (stationary
    # baseline -- prey never changes strategy -- used to measure how much
    # each mechanism's performance costs/degrades under the regime shift)
    env_regime_schedule: str = "cyclic"
    env_fixed_regime: str = "flee_nearest"
    # steps between regime shifts -- the "frequency" axis. Default 50 (5
    # regimes x 50 steps = one full cyclic pass per 250-step episode) is
    # what every condition's main-sweep results use. Lower = more frequent
    # shifts (more segments per episode, pool cycles more than once);
    # higher = less frequent (fewer distinct regimes seen per episode,
    # since the scheduler always restarts at regime_pool[0] on reset).
    env_regime_period: int = 50
    # override the environment's regime_pool (e.g. a single-element tuple for
    # a fair, apples-to-apples stationary baseline that still segments into
    # 50-step chunks like the shifting condition, just always the same
    # regime); None -> use the environment's own 5-regime default
    env_regime_pool: object = None
