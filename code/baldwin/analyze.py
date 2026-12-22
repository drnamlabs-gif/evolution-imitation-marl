# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Aggregate sweep_worker.py CSV outputs into the plots/tables report.tex
needs. Uses `env_steps` (total environment interaction consumed), NOT
`generation`, as the shared x-axis / windowing unit across conditions --
"generation" means a different amount of environment interaction for
pure_rl (1 episode) vs pure_ec/baldwin (pop_size x episodes_per_individual),
so comparing/aligning by generation index would be an apples-to-oranges
mistake. All conditions in a sweep are run with the same `total_env_steps`
budget (see baldwin_config.py / train.py:derive_schedule), so env_steps is
the only fair shared currency.
"""

import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = "results"
FIG_DIR = "../../figures"
CONDITIONS = ["pure_rl", "pure_ec", "baldwin", "baldwin_social"]
LABELS = {
    "pure_rl": "pure-RL",
    "pure_ec": "pure-EC",
    "baldwin": "Baldwin",
    "baldwin_social": "Baldwin+social",
}
COLORS = {
    "pure_rl": "tab:gray",
    "pure_ec": "tab:orange",
    "baldwin": "tab:blue",
    "baldwin_social": "tab:red",
}
POOLED_FRACTION = 0.2  # "converged" window = last 20% of each condition's own env-step budget


def load_all(pattern):
    frames = []
    for path in glob.glob(os.path.join(RESULTS_DIR, pattern)):
        frames.append(pd.read_csv(path))
    if not frames:
        raise RuntimeError(f"no files matched {pattern} in {RESULTS_DIR}")
    return pd.concat(frames, ignore_index=True)


def plot_fitness_curves(gen_df):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for cond in CONDITIONS:
        sub = gen_df[gen_df.condition == cond]
        if sub.empty:
            continue
        stats = (
            sub.groupby("generation")
            .agg(mean=("best_fitness", "mean"), std=("best_fitness", "std"), env_steps=("env_steps", "first"))
            .reset_index()
        )
        ax.plot(stats.env_steps, stats["mean"], label=LABELS[cond], color=COLORS[cond])
        ax.fill_between(
            stats.env_steps,
            stats["mean"] - stats["std"].fillna(0),
            stats["mean"] + stats["std"].fillna(0),
            color=COLORS[cond],
            alpha=0.15,
        )
    ax.set_xlabel("total environment steps consumed (shared budget)")
    ax.set_ylabel("best-genome fitness")
    ax.set_title("Fitness vs. env-step budget (mean $\\pm$ std, 30 seeds)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fitness_curves.png")
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


def _pooled_mask(df, cond):
    sub = df[df.condition == cond]
    if sub.empty:
        return sub
    cutoff = sub.env_steps.max() * (1 - POOLED_FRACTION)
    return sub[sub.env_steps > cutoff]


def plot_segment_recovery(seg_df, gen_df):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.4, 3.6))

    for cond in CONDITIONS:
        sub = _pooled_mask(seg_df, cond)
        if sub.empty:
            continue
        stats = sub.groupby("segment_index")["segment_reward"].agg(["mean", "std"]).reset_index()
        ax.errorbar(
            stats.segment_index, stats["mean"], yerr=stats["std"].fillna(0),
            label=LABELS[cond], color=COLORS[cond], marker="o", capsize=3,
        )

    seg_names = seg_df.drop_duplicates("segment_index").sort_values("segment_index")
    ax.set_xticks(seg_names.segment_index)
    ax.set_xticklabels(seg_names.regime, rotation=30, ha="right", fontsize=8)
    ax.set_xlabel("regime segment (in schedule order)")
    ax.set_ylabel("segment reward")
    ax.set_title(f"Post-shift recovery (last {int(POOLED_FRACTION*100)}% of env-step budget, 30 seeds)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "segment_recovery.png")
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


def summary_table(gen_df):
    final = gen_df.loc[gen_df.groupby(["condition", "seed"])["generation"].idxmax()]
    stats = final.groupby("condition")["best_fitness"].agg(["mean", "std", "count"]).reindex(CONDITIONS)
    print("\nFinal-checkpoint best-fitness summary (n=30 seeds, noisy):")
    print(stats)
    stats.to_csv(os.path.join(RESULTS_DIR, "final_summary.csv"))

    pooled_frames = [_pooled_mask(gen_df, c) for c in CONDITIONS]
    pooled = pd.concat([p for p in pooled_frames if not p.empty], ignore_index=True)
    pooled_stats = pooled.groupby("condition")["best_fitness"].agg(["mean", "std", "count"]).reindex(CONDITIONS)
    print(f"\nLast-{int(POOLED_FRACTION*100)}%-of-budget pooled best-fitness summary (more robust):")
    print(pooled_stats)
    pooled_stats.to_csv(os.path.join(RESULTS_DIR, "pooled_summary.csv"))
    return stats, pooled_stats


def main():
    gen_df = load_all("*_generations.csv")
    seg_df = load_all("*_segments.csv")
    plot_fitness_curves(gen_df)
    plot_segment_recovery(seg_df, gen_df)
    summary_table(gen_df)


if __name__ == "__main__":
    main()
