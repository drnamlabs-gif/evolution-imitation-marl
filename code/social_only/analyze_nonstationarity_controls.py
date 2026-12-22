# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Tests whether the findings in analyze_2x2.py (evolution x imitation
interaction) and analyze_mechanism.py (evolution dominates pure_rl) are
genuine signatures of co-player NON-STATIONARITY, or would appear
identically under a stationary co-player / regardless of shift frequency
-- the control requested after the "this doesn't transfer, loses the
paper's own identity" critique (discussion log). Two checks:

  1. Does the evolution x imitation interaction (significant under the
     shifting/period=50 regime) survive, weaken, or vanish under a
     STATIONARY co-player?
  2. Does the evolution-vs-RL gap (pure_ec vs pure_rl) scale with shift
     FREQUENCY (stationary -> period=125 -> period=50 -> period=25), or
     stay flat regardless of how often the co-player changes?
"""

import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

BALDWIN_DIR = os.path.join("..", "baldwin", "results")
BALDWIN_BASELINE_DIR = os.path.join("..", "baldwin", "results_baseline")
BALDWIN_FREQ_DIR = os.path.join("..", "baldwin", "results_frequency")
SOCIAL_ONLY_DIR = "results"
SOCIAL_ONLY_BASELINE_DIR = "results_baseline"
POOLED_FRACTION = 0.2
N_BOOT = 10000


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


def bootstrap_d_ci(a, b, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    ds = np.empty(n_boot)
    for i in range(n_boot):
        ra = rng.choice(a, size=len(a), replace=True)
        rb = rng.choice(b, size=len(b), replace=True)
        pooled_sd = np.sqrt((ra.var(ddof=1) + rb.var(ddof=1)) / 2)
        ds[i] = (ra.mean() - rb.mean()) / pooled_sd if pooled_sd > 0 else 0.0
    return np.percentile(ds, [2.5, 97.5])


def report_pair(name_a, a, name_b, b):
    t_stat, t_p = stats.ttest_ind(a, b, equal_var=False)
    u_stat, u_p = stats.mannwhitneyu(a, b, alternative="two-sided")
    d = cohens_d(a, b)
    d_lo, d_hi = bootstrap_d_ci(a, b)
    print(f"  {name_a} (mean={a.mean():.3f}, sd={a.std(ddof=1):.3f}) vs "
          f"{name_b} (mean={b.mean():.3f}, sd={b.std(ddof=1):.3f}): "
          f"t={t_stat:.3f} p={t_p:.4f}  MW p={u_p:.4f}  d={d:.3f} [{d_lo:.3f}, {d_hi:.3f}]")
    return dict(mean_a=a.mean(), mean_b=b.mean(), t_p=t_p, u_p=u_p, d=d, d_lo=d_lo, d_hi=d_hi)


def interaction_test(bs, b, so, pr):
    groups = [bs, b, so, pr]
    coefs = [1, -1, -1, 1]
    contrast = sum(c * g.mean() for c, g in zip(coefs, groups))
    var_terms = [g.var(ddof=1) / len(g) for g in groups]
    se = np.sqrt(sum(var_terms))
    t_stat = contrast / se
    df = (sum(var_terms) ** 2) / sum(v ** 2 / (len(g) - 1) for v, g in zip(var_terms, groups))
    p = 2 * stats.t.sf(abs(t_stat), df)
    print(f"  contrast (bs-b)-(so-pr) = {contrast:+.3f}  t={t_stat:.3f} df={df:.1f} p={p:.4f}")
    return dict(contrast=contrast, t_stat=t_stat, df=df, p=p)


def main():
    print("=" * 70)
    print("CHECK 1: evolution x imitation interaction -- shifting vs stationary")
    print("=" * 70)

    print("\n-- shifting (period=50, main sweep) --")
    pr_shift = load_per_seed(BALDWIN_DIR, "pure_rl", "cyclic")
    so_shift = load_per_seed(SOCIAL_ONLY_DIR, "social_only", "cyclic")
    b_shift = load_per_seed(BALDWIN_DIR, "baldwin", "cyclic")
    bs_shift = load_per_seed(BALDWIN_DIR, "baldwin_social", "cyclic")
    r_shift = interaction_test(bs_shift, b_shift, so_shift, pr_shift)

    print("\n-- stationary --")
    pr_stat = load_per_seed(BALDWIN_BASELINE_DIR, "pure_rl", "stationary")
    so_stat = load_per_seed(SOCIAL_ONLY_BASELINE_DIR, "social_only", "stationary")
    b_stat = load_per_seed(BALDWIN_BASELINE_DIR, "baldwin", "stationary")
    bs_stat = load_per_seed(BALDWIN_BASELINE_DIR, "baldwin_social", "stationary")
    r_stat = interaction_test(bs_stat, b_stat, so_stat, pr_stat)

    print(f"\n  => interaction p: shifting={r_shift['p']:.4f}  stationary={r_stat['p']:.4f}")
    print(f"  => contrast magnitude: shifting={r_shift['contrast']:+.3f}  stationary={r_stat['contrast']:+.3f}")

    print("\n" + "=" * 70)
    print("CHECK 2: evolution-vs-RL gap (pure_ec vs pure_rl) across shift frequency")
    print("=" * 70)

    freq_points = []

    pr0 = load_per_seed(BALDWIN_BASELINE_DIR, "pure_rl", "stationary")
    ec0 = load_per_seed(BALDWIN_BASELINE_DIR, "pure_ec", "stationary")
    print("\n-- stationary (period=inf) --")
    r = report_pair("pure_ec", ec0, "pure_rl", pr0)
    freq_points.append(("stationary", r))

    pr1 = load_per_seed(BALDWIN_FREQ_DIR, "pure_rl", "period125")
    ec1 = load_per_seed(BALDWIN_FREQ_DIR, "pure_ec", "period125")
    print("\n-- period=125 (low frequency) --")
    r = report_pair("pure_ec", ec1, "pure_rl", pr1)
    freq_points.append(("period125", r))

    pr2 = load_per_seed(BALDWIN_DIR, "pure_rl", "cyclic")
    ec2 = load_per_seed(BALDWIN_DIR, "pure_ec", "cyclic")
    print("\n-- period=50 (medium, main sweep) --")
    r = report_pair("pure_ec", ec2, "pure_rl", pr2)
    freq_points.append(("period50", r))

    pr3 = load_per_seed(BALDWIN_FREQ_DIR, "pure_rl", "period25")
    ec3 = load_per_seed(BALDWIN_FREQ_DIR, "pure_ec", "period25")
    print("\n-- period=25 (high frequency) --")
    r = report_pair("pure_ec", ec3, "pure_rl", pr3)
    freq_points.append(("period25", r))

    print("\n  => Cohen's d (pure_ec - pure_rl) by frequency, stationary -> high-frequency:")
    for label, r in freq_points:
        print(f"     {label:12s} d={r['d']:+.3f}  gap(mean_ec-mean_rl)={r['mean_a']-r['mean_b']:+.3f}")

    pd.DataFrame([{"label": l, **r} for l, r in freq_points]).to_csv(
        os.path.join(BALDWIN_FREQ_DIR, "frequency_dose_response.csv"), index=False
    )
    print(f"\nsaved {os.path.join(BALDWIN_FREQ_DIR, 'frequency_dose_response.csv')}")


if __name__ == "__main__":
    main()
