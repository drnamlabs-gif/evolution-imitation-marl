# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Generate the paper's environment/problem figure: one panel per scripted
prey regime (all five), same predator team, to show readers the actual
task before any mechanism is described -- the prey's *strategy* changes
on a controlled schedule across these five panels, not the environment
itself.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import PredatorPreyConfig
from env import PredatorPreyEnv


def rollout_trail(regime, seed, n_steps=60):
    cfg = PredatorPreyConfig(
        n_predators=3, n_prey=1, max_steps=n_steps,
        regime_schedule="fixed", fixed_regime=regime, seed=seed,
    )
    env = PredatorPreyEnv(cfg)
    obs, infos = env.reset(seed=seed)
    rng = np.random.default_rng(seed)

    pred_trail = [env.predator_pos.copy()]
    prey_trail = [env.prey_pos.copy()]
    for _ in range(n_steps):
        # simple pursuit heuristic for predators, just for a legible illustration
        actions = {}
        for i, a in enumerate(env.possible_agents):
            to_prey = env.prey_pos[0] - env.predator_pos[i]
            norm = np.linalg.norm(to_prey)
            direction = to_prey / norm if norm > 1e-6 else rng.uniform(-1, 1, size=2)
            actions[a] = np.clip(direction + rng.normal(scale=0.15, size=2), -1, 1).astype(np.float32)
        obs, rewards, terms, truncs, infos = env.step(actions)
        pred_trail.append(env.predator_pos.copy())
        prey_trail.append(env.prey_pos.copy())
        if len(env.agents) == 0:
            break
    return np.array(pred_trail), np.array(prey_trail), cfg.world_size, cfg.capture_radius


def plot_panel(ax, pred_trail, prey_trail, world_size, capture_radius, title):
    n_pred = pred_trail.shape[1]
    colors = plt.cm.Reds(np.linspace(0.4, 0.9, n_pred))
    for i in range(n_pred):
        ax.plot(pred_trail[:, i, 0], pred_trail[:, i, 1], "-", color=colors[i], alpha=0.5, linewidth=1.2)
        ax.scatter(*pred_trail[-1, i], color=colors[i], marker="^", s=110, zorder=5,
                   label="predator" if i == 0 else None, edgecolors="black", linewidths=0.5)
        circle = plt.Circle(pred_trail[-1, i], capture_radius, color=colors[i], alpha=0.15, zorder=1)
        ax.add_patch(circle)

    ax.plot(prey_trail[:, 0, 0], prey_trail[:, 0, 1], "-", color="tab:blue", alpha=0.6, linewidth=1.5)
    ax.scatter(*prey_trail[-1, 0], color="tab:blue", marker="o", s=130, zorder=5,
               label="prey (co-player)", edgecolors="black", linewidths=0.5)
    ax.scatter(*prey_trail[0, 0], color="tab:blue", marker="o", s=40, alpha=0.3, zorder=4)

    ax.set_xlim(0, world_size)
    ax.set_ylim(0, world_size)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#888888")


REGIMES = ["flee_nearest", "flee_centroid", "random_walk", "erratic", "freeze"]
TITLES = {
    "flee_nearest": "flee_nearest",
    "flee_centroid": "flee_centroid",
    "random_walk": "random_walk",
    "erratic": "erratic",
    "freeze": "freeze",
}


def main():
    fig, axes = plt.subplots(1, len(REGIMES), figsize=(14.0, 3.0))

    for ax, regime in zip(axes, REGIMES):
        pred, prey, size, r = rollout_trail(regime, seed=3)
        plot_panel(ax, pred, prey, size, r, TITLES[regime])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("The predator-prey testbed under all five scripted prey regimes "
                 "(the co-player's strategy; same seed, same predator policy)", fontsize=11)
    fig.tight_layout(rect=[0, 0.08, 1, 0.88])

    out_path = "../../figures/env_regimes_montage.png"
    import os
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
