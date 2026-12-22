# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Apples-to-apples comparison: does performance on the SAME regime
(flee_nearest) degrade when a genome must also handle other regimes later in
its lifetime (the "shifting" condition), vs. a specialist that only ever
sees flee_nearest for its whole 250-step episode (the "stationary"
condition)?

Statistics: ONE summary value per seed (per_50step for stationary; the
flee_nearest pre-shift segment_reward for shifting), matching
analyze_stats.py's unit of analysis (see report.tex Section 7 on
pseudo-replication) -- generations/episodes within a seed are not
independent draws, so all significance tests use n=30 independent seeds per
condition, not pooled rows.
"""

import glob
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

STATIONARY_DIR = "results_baseline"
SHIFTING_DIR = "results"
FIG_DIR = "../../figures"
POOLED_FRACTION = 0.2
CONDITIONS = ["pure_rl", "pure_ec"]


def load_all(directory, pattern):
    frames = [pd.read_csv(p) for p in glob.glob(os.path.join(directory, pattern))]
    if not frames:
        raise RuntimeError(f"no files matched {pattern} in {directory}")
    return pd.concat(frames, ignore_index=True)


def per_seed_stationary(cond):
    df = load_all(STATIONARY_DIR, "*_generations.csv")
    sub = df[df.condition == cond]
    vals = []
    for seed, g in sub.groupby("seed"):
        cutoff = g.env_steps.max() * (1 - POOLED_FRACTION)
        vals.append(g[g.env_steps > cutoff].best_fitness.mean() / 5.0)
    return np.array(vals)


def per_seed_shifting(cond):
    df = load_all(SHIFTING_DIR, "*_segments.csv")
    sub = df[(df.condition == cond) & (df.segment_index == 0)]
    vals = []
    for seed, g in sub.groupby("seed"):
        cutoff = g.env_steps.max() * (1 - POOLED_FRACTION)
        vals.append(g[g.env_steps > cutoff].segment_reward.mean())
    return np.array(vals)


def cohens_d(a, b):
    na, nb = len(a), len(b)
    pooled_sd = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / pooled_sd


def bootstrap_d_ci(a, b, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    ds = np.empty(n_boot)
    for i in range(n_boot):
        ra = rng.choice(a, size=len(a), replace=True)
        rb = rng.choice(b, size=len(b), replace=True)
        psd = np.sqrt((ra.var(ddof=1) + rb.var(ddof=1)) / 2)
        ds[i] = (ra.mean() - rb.mean()) / psd if psd > 0 else 0.0
    return np.percentile(ds, [2.5, 97.5])


def main():
    results = {}
    for cond in CONDITIONS:
        stat_vals = per_seed_stationary(cond)
        shift_vals = per_seed_shifting(cond)
        t_stat, t_p = stats.ttest_ind(stat_vals, shift_vals, equal_var=False)
        u_stat, u_p = stats.mannwhitneyu(stat_vals, shift_vals, alternative="two-sided")
        d = cohens_d(stat_vals, shift_vals)
        d_lo, d_hi = bootstrap_d_ci(stat_vals, shift_vals)
        results[cond] = dict(
            stat_mean=stat_vals.mean(), stat_sd=stat_vals.std(ddof=1), n_stat=len(stat_vals),
            shift_mean=shift_vals.mean(), shift_sd=shift_vals.std(ddof=1), n_shift=len(shift_vals),
            t_stat=t_stat, t_p=t_p, u_stat=u_stat, u_p=u_p, d=d, d_lo=d_lo, d_hi=d_hi,
        )
        r = results[cond]
        print(f"{cond}: stationary={r['stat_mean']:.2f}+-{r['stat_sd']:.2f} (n={r['n_stat']}) "
              f"-> shifting={r['shift_mean']:.2f}+-{r['shift_sd']:.2f} (n={r['n_shift']})")
        print(f"  Welch's t: t={t_stat:.3f}, p={t_p:.4f}   Mann-Whitney: U={u_stat:.1f}, p={u_p:.4f}")
        print(f"  Cohen's d={d:.3f}  (95% CI [{d_lo:.3f}, {d_hi:.3f}])")

    pd.DataFrame(results).T.to_csv(os.path.join(STATIONARY_DIR, "stationary_vs_shifting_stats.csv"))

    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    x = range(len(CONDITIONS))
    width = 0.35
    stat_means = [results[c]["stat_mean"] for c in CONDITIONS]
    stat_errs = [results[c]["stat_sd"] for c in CONDITIONS]
    shift_means = [results[c]["shift_mean"] for c in CONDITIONS]
    shift_errs = [results[c]["shift_sd"] for c in CONDITIONS]

    ax.bar([i - width / 2 for i in x], stat_means, width, yerr=stat_errs, capsize=4,
           label="stationary (specialist)", color="tab:green")
    ax.bar([i + width / 2 for i in x], shift_means, width, yerr=shift_errs, capsize=4,
           label="shifting (generalist, pre-shift)", color="tab:purple")
    ax.set_xticks(list(x))
    ax.set_xticklabels(["pure-RL\n(PPO)", "pure-EC"])
    ax.set_ylabel("reward per ~50-step flee_nearest segment")
    ax.set_title("Cost of co-player non-stationarity\n(same regime, specialist vs. generalist, n=30/group)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "stationary_vs_shifting.png")
    fig.savefig(out, dpi=200)
    print(f"saved {out}")

    return results


if __name__ == "__main__":
    main()
