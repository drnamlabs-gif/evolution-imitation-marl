# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Proper statistical analysis: ONE summary value per seed (mean of the last
20% of that seed's own env-step budget) as the unit of analysis -- this is
the only valid unit, since generations/episodes within a seed are
autocorrelated samples from a single trajectory, not independent draws (see
report.tex Section 7). With n=30 independent seeds per condition, we report:
  - per-seed summary stats (mean, std, n)
  - Welch's t-test (does not assume equal variance) and Mann-Whitney U
    (nonparametric robustness check) for each pairwise comparison
  - Cohen's d effect size with a bootstrap 95% CI
  - achieved power for the observed effect size at n=30 (post-hoc, for
    context only -- see the caveats about post-hoc power in the writeup)
"""

import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

RESULTS_DIR = "results"
CONDITIONS = ["pure_rl", "pure_ec", "baldwin", "baldwin_social"]
POOLED_FRACTION = 0.2
PAIRS = [("baldwin", "pure_ec"), ("baldwin_social", "baldwin"), ("pure_ec", "pure_rl")]
N_BOOT = 10000


def load_per_seed_summary():
    frames = [pd.read_csv(p) for p in glob.glob(os.path.join(RESULTS_DIR, "*_generations.csv"))]
    df = pd.concat(frames, ignore_index=True)
    df = df[df.condition.isin(CONDITIONS)]

    per_seed = {}
    for cond in CONDITIONS:
        sub = df[df.condition == cond]
        vals = []
        for seed, g in sub.groupby("seed"):
            cutoff = g.env_steps.max() * (1 - POOLED_FRACTION)
            vals.append(g[g.env_steps > cutoff].best_fitness.mean())
        per_seed[cond] = np.array(vals)
    return per_seed


def cohens_d(a, b):
    na, nb = len(a), len(b)
    pooled_sd = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / pooled_sd


def bootstrap_d_ci(a, b, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    ds = np.empty(n_boot)
    for i in range(n_boot):
        ra = rng.choice(a, size=len(a), replace=True)
        rb = rng.choice(b, size=len(b), replace=True)
        pooled_sd = np.sqrt((ra.var(ddof=1) + rb.var(ddof=1)) / 2)
        ds[i] = (ra.mean() - rb.mean()) / pooled_sd if pooled_sd > 0 else 0.0
    return np.percentile(ds, [2.5, 97.5])


def achieved_power(d, n, alpha=0.05):
    """Post-hoc power for a two-sample t-test, given observed d and n/group."""
    from scipy.stats import nct
    df = 2 * n - 2
    ncp = d * np.sqrt(n / 2)
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    power = 1 - nct.cdf(t_crit, df, ncp) + nct.cdf(-t_crit, df, ncp)
    return power


def main():
    per_seed = load_per_seed_summary()

    print("Per-seed summary (mean of last 20% of env-step budget), n = number of seeds:")
    for cond in CONDITIONS:
        v = per_seed[cond]
        sem = v.std(ddof=1) / np.sqrt(len(v))
        ci = stats.t.interval(0.95, len(v) - 1, loc=v.mean(), scale=sem)
        print(f"  {cond:16s} n={len(v):3d}  mean={v.mean():7.3f}  sd={v.std(ddof=1):6.3f}  "
              f"95% CI=({ci[0]:.2f}, {ci[1]:.2f})")

    print("\nPairwise comparisons:")
    for a_name, b_name in PAIRS:
        a, b = per_seed[a_name], per_seed[b_name]
        t_stat, t_p = stats.ttest_ind(a, b, equal_var=False)
        u_stat, u_p = stats.mannwhitneyu(a, b, alternative="two-sided")
        d = cohens_d(a, b)
        d_ci = bootstrap_d_ci(a, b)
        power = achieved_power(abs(d), min(len(a), len(b)))
        print(f"\n  {a_name} vs {b_name}  (n={len(a)} vs n={len(b)}):")
        print(f"    Welch's t-test:     t={t_stat:.3f}, p={t_p:.4f}")
        print(f"    Mann-Whitney U:     U={u_stat:.1f}, p={u_p:.4f}")
        print(f"    Cohen's d:          {d:.3f}  (95% bootstrap CI: [{d_ci[0]:.3f}, {d_ci[1]:.3f}])")
        print(f"    Achieved power:     {power:.3f} (post-hoc, at observed d and n={min(len(a),len(b))}/group)")

    out_rows = []
    for a_name, b_name in PAIRS:
        a, b = per_seed[a_name], per_seed[b_name]
        t_stat, t_p = stats.ttest_ind(a, b, equal_var=False)
        u_stat, u_p = stats.mannwhitneyu(a, b, alternative="two-sided")
        d = cohens_d(a, b)
        d_lo, d_hi = bootstrap_d_ci(a, b)
        out_rows.append({
            "comparison": f"{a_name}_vs_{b_name}", "n_a": len(a), "n_b": len(b),
            "mean_a": a.mean(), "mean_b": b.mean(),
            "t_stat": t_stat, "t_p": t_p, "u_stat": u_stat, "u_p": u_p,
            "cohens_d": d, "d_ci_lo": d_lo, "d_ci_hi": d_hi,
        })
    pd.DataFrame(out_rows).to_csv(os.path.join(RESULTS_DIR, "stats_summary.csv"), index=False)
    print(f"\nsaved {os.path.join(RESULTS_DIR, 'stats_summary.csv')}")


if __name__ == "__main__":
    main()
