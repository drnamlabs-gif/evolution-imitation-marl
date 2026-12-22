# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Generates the paper's three Results figures from the already-computed
per-seed sweep data (no new runs). Figures:
  A: fig_main_bars.png     -- all six conditions, mean +- sd bar chart
  B: fig_interaction.png   -- the evolution x imitation interaction plot,
                               shifting vs stationary side by side
  D: fig_frequency.png     -- Cohen's d (pure-EC vs pure-RL) across shift
                               frequency, stationary -> high-frequency
"""

import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BALDWIN_DIR = os.path.join("..", "baldwin", "results")
BALDWIN_BASELINE_DIR = os.path.join("..", "baldwin", "results_baseline")
BALDWIN_FREQ_DIR = os.path.join("..", "baldwin", "results_frequency")
SOCIAL_ONLY_DIR = "results"
SOCIAL_ONLY_BASELINE_DIR = "results_baseline"
FIG_DIR = os.path.join("..", "..", "figures")
POOLED_FRACTION = 0.2

os.makedirs(FIG_DIR, exist_ok=True)


def load_per_seed(results_dir, cond, label):
    frames = [pd.read_csv(p) for p in glob.glob(os.path.join(results_dir, f"{cond}_{label}_*_generations.csv"))]
    if not frames:
        raise RuntimeError(f"no files for condition={cond} label={label} in {results_dir}")
    df = pd.concat(frames, ignore_index=True)
    df = df[(df.condition == cond) & (df.label == label)]
    vals = []
    for seed, g in df.groupby("seed"):
        cutoff = g.env_steps.max() * (1 - POOLED_FRACTION)
        vals.append(g[g.env_steps > cutoff].best_fitness.mean())
    return np.array(vals)


def cohens_d(a, b):
    na, nb = len(a), len(b)
    pooled_sd = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / pooled_sd


# ---------------------------------------------------------------- Figure A
def figure_a():
    order = [
        ("pure-RL", BALDWIN_DIR, "pure_rl", "cyclic"),
        ("social-only", SOCIAL_ONLY_DIR, "social_only", "cyclic"),
        ("pure-EC", BALDWIN_DIR, "pure_ec", "cyclic"),
        ("evo-imitation-only", "..\\evo_imitation_only\\results".replace("\\", os.sep), "evo_imitation_only", "cyclic"),
        ("Baldwin", BALDWIN_DIR, "baldwin", "cyclic"),
        ("Baldwin+social", BALDWIN_DIR, "baldwin_social", "cyclic"),
    ]
    means, sds, labels = [], [], []
    for name, d, cond, label in order:
        v = load_per_seed(d, cond, label)
        means.append(v.mean())
        sds.append(v.std(ddof=1))
        labels.append(name)

    colors = ["#999999", "#4C72B0", "#999999", "#DD8452", "#999999", "#DD8452"]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=sds, capsize=4, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Fitness (mean $\\pm$ sd, $n{=}30$)")
    ax.set_title("All six conditions, shifting co-player ($T{=}50$)")
    ax.axvspan(-0.5, 1.5, color="#4C72B0", alpha=0.06)
    ax.axvspan(1.5, 5.5, color="#DD8452", alpha=0.06)
    ax.text(0.5, ax.get_ylim()[1] * 0.95, "no evolution", ha="center", fontsize=8, color="#4C72B0")
    ax.text(3.5, ax.get_ylim()[1] * 0.95, "evolution", ha="center", fontsize=8, color="#DD8452")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig_main_bars.png")
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


# ---------------------------------------------------------------- Figure B
def figure_b():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True, constrained_layout=True)

    for ax, regime_label, src in [
        (axes[0], "Shifting ($T{=}50$)", (BALDWIN_DIR, "cyclic", SOCIAL_ONLY_DIR, "cyclic")),
        (axes[1], "Stationary", (BALDWIN_BASELINE_DIR, "stationary", SOCIAL_ONLY_BASELINE_DIR, "stationary")),
    ]:
        bdir, blabel, sdir, slabel = src
        pure_rl = load_per_seed(bdir, "pure_rl", blabel)
        baldwin = load_per_seed(bdir, "baldwin", blabel)
        social_only = load_per_seed(sdir, "social_only", slabel)
        baldwin_social = load_per_seed(bdir, "baldwin_social", blabel)

        no_evo = [pure_rl.mean(), social_only.mean()]
        evo = [baldwin.mean(), baldwin_social.mean()]
        no_evo_sd = [pure_rl.std(ddof=1) / np.sqrt(len(pure_rl)), social_only.std(ddof=1) / np.sqrt(len(social_only))]
        evo_sd = [baldwin.std(ddof=1) / np.sqrt(len(baldwin)), baldwin_social.std(ddof=1) / np.sqrt(len(baldwin_social))]

        x = [0, 1]
        ax.errorbar(x, no_evo, yerr=no_evo_sd, marker="o", capsize=4, color="#4C72B0",
                    label="no evolution", linewidth=2)
        ax.errorbar(x, evo, yerr=evo_sd, marker="s", capsize=4, color="#DD8452",
                    label="evolution", linewidth=2)
        ax.set_xticks(x)
        ax.set_xticklabels(["no imitation", "imitation"])
        ax.set_title(regime_label, fontsize=10)
        ax.set_xlim(-0.3, 1.3)

    axes[0].set_ylabel("Fitness (mean $\\pm$ s.e., $n{=}30$)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Evolution $\\times$ imitation interaction: imitation helps only without evolution,\n"
                 "in both the shifting and stationary co-player regimes", fontsize=10)
    out = os.path.join(FIG_DIR, "fig_interaction.png")
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


# ---------------------------------------------------------------- Figure D
def figure_d():
    points = [
        ("stationary", BALDWIN_BASELINE_DIR, "stationary"),
        ("125", BALDWIN_FREQ_DIR, "period125"),
        ("50", BALDWIN_DIR, "cyclic"),
        ("25", BALDWIN_FREQ_DIR, "period25"),
    ]
    xs, ds, d_los, d_his = [], [], [], []
    rng = np.random.default_rng(0)
    for name, d, label in points:
        ec = load_per_seed(d, "pure_ec", label)
        rl = load_per_seed(d, "pure_rl", label)
        ds.append(cohens_d(ec, rl))
        boots = np.empty(2000)
        for i in range(2000):
            re = rng.choice(ec, size=len(ec), replace=True)
            rr = rng.choice(rl, size=len(rl), replace=True)
            boots[i] = cohens_d(re, rr)
        d_los.append(np.percentile(boots, 2.5))
        d_his.append(np.percentile(boots, 97.5))
        xs.append(name)

    x_pos = [0, 1, 2, 3]  # stationary, T=125 (low freq), T=50 (med), T=25 (high freq)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    yerr = [np.array(ds) - np.array(d_los), np.array(d_his) - np.array(ds)]
    ax.errorbar(x_pos, ds, yerr=yerr, marker="o", capsize=4, color="#DD8452", linewidth=2)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["stationary", "$T{=}125$\n(low freq.)", "$T{=}50$\n(medium)", "$T{=}25$\n(high freq.)"])
    ax.set_ylabel("Cohen's $d$ (pure-EC vs.\\ pure-RL)")
    ax.set_title("Evolution's advantage over individual RL does not grow\nwith co-player shift frequency")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig_frequency.png")
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


# ---------------------------------------------------------------- Figure C
def load_segments_last20pct(results_dir, cond, label, seed):
    frames = [pd.read_csv(p) for p in glob.glob(os.path.join(results_dir, f"{cond}_{label}_seed{seed}_segments.csv"))]
    df = pd.concat(frames, ignore_index=True)
    cutoff = df.env_steps.max() * (1 - POOLED_FRACTION)
    df = df[df.env_steps > cutoff]
    # keep one full regime cycle in schedule order (segment_index 0..4; index 5 is
    # the known off-by-one boundary artifact at episode end, see Limitations)
    order = ["flee_nearest", "random_walk", "flee_centroid", "erratic", "freeze"]
    means = df[df.segment_index < 5].groupby("segment_index").segment_reward.mean()
    return [means.get(i, 0.0) for i in range(5)], order


def figure_c(seed=0):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    width = 0.35
    x = np.arange(5)

    rl_vals, order = load_segments_last20pct(BALDWIN_DIR, "pure_rl", "cyclic", seed)
    bw_vals, _ = load_segments_last20pct(BALDWIN_DIR, "baldwin", "cyclic", seed)

    ax.bar(x - width / 2, rl_vals, width, label="pure-RL", color="#999999", edgecolor="black", linewidth=0.5)
    ax.bar(x + width / 2, bw_vals, width, label="Baldwin", color="#DD8452", edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Segment reward")
    ax.set_title(f"One representative run (seed {seed}): reward by regime segment,\n"
                 "averaged over the last 20\\% of training, in schedule order")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig_segments_anecdote.png")
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


if __name__ == "__main__":
    figure_a()
    figure_b()
    figure_c()
    figure_d()
