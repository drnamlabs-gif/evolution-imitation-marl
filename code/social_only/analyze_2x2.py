# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Completes the (evolution x social) 2x2 analysis using the existing
../baldwin/results (pure_rl, pure_ec, baldwin, baldwin_social) plus this
folder's own results (social_only). Same unit of analysis as
../baldwin/analyze_stats.py: ONE summary value per seed (mean of the last
20% of that seed's own env-step budget), n=30 independent seeds/condition.

Key comparisons:
  social_only vs pure_rl       -- does imitation help WITHOUT evolution?
  baldwin_social vs baldwin    -- does imitation help WITH evolution? (already
                                   reported as H2 in report.tex; repeated here
                                   for the interaction contrast below)
  interaction = (baldwin_social - baldwin) - (social_only - pure_rl)
                                -- does evolution change imitation's benefit?
"""

import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

BALDWIN_RESULTS_DIR = os.path.join("..", "baldwin", "results")
SOCIAL_ONLY_RESULTS_DIR = "results"
POOLED_FRACTION = 0.2
N_BOOT = 10000


def load_per_seed_summary(results_dir, cond):
    frames = [pd.read_csv(p) for p in glob.glob(os.path.join(results_dir, f"{cond}_*_generations.csv"))]
    if not frames:
        raise RuntimeError(f"no generations.csv found for condition={cond} in {results_dir}")
    df = pd.concat(frames, ignore_index=True)
    df = df[df.condition == cond]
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


def achieved_power(d, n, alpha=0.05):
    from scipy.stats import nct
    df = 2 * n - 2
    ncp = d * np.sqrt(n / 2)
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    return 1 - nct.cdf(t_crit, df, ncp) + nct.cdf(-t_crit, df, ncp)


def report_pair(name_a, a, name_b, b):
    t_stat, t_p = stats.ttest_ind(a, b, equal_var=False)
    u_stat, u_p = stats.mannwhitneyu(a, b, alternative="two-sided")
    d = cohens_d(a, b)
    d_lo, d_hi = bootstrap_d_ci(a, b)
    power = achieved_power(abs(d), min(len(a), len(b)))
    print(f"\n  {name_a} (n={len(a)}, mean={a.mean():.3f}, sd={a.std(ddof=1):.3f}) vs "
          f"{name_b} (n={len(b)}, mean={b.mean():.3f}, sd={b.std(ddof=1):.3f}):")
    print(f"    Welch's t-test:  t={t_stat:.3f}, p={t_p:.4f}")
    print(f"    Mann-Whitney U:  U={u_stat:.1f}, p={u_p:.4f}")
    print(f"    Cohen's d:       {d:.3f}  (95% bootstrap CI: [{d_lo:.3f}, {d_hi:.3f}])")
    print(f"    Achieved power:  {power:.3f}")
    return dict(comparison=f"{name_a}_vs_{name_b}", n_a=len(a), n_b=len(b), mean_a=a.mean(), mean_b=b.mean(),
                t_stat=t_stat, t_p=t_p, u_stat=u_stat, u_p=u_p, cohens_d=d, d_ci_lo=d_lo, d_ci_hi=d_hi, power=power)


def interaction_test(bs, b, so, pr, n_boot=N_BOOT, seed=0):
    """Welch-Satterthwaite test for the linear contrast
    (baldwin_social - baldwin) - (social_only - pure_rl), i.e. whether
    evolution changes imitation's benefit. All four groups are independent
    (different seeds), so this is NOT a paired/repeated-measures contrast --
    it's a linear combination of 4 independent means with coefficients
    (+1, -1, -1, +1). Variance of the contrast is the sum of each group's
    variance/n (no covariance terms, since groups are independent); the
    Welch-Satterthwaite approximation gives the df for a t-test on that
    contrast without assuming the 4 groups share a common variance -- the
    same equal-variance assumption this project already avoids elsewhere
    (Welch's t over pooled-variance t) would be a poor fit here given how
    different the 4 groups' sds are (e.g. pure_rl's sd=10.7 vs
    baldwin_social's sd=4.5)."""
    groups = [bs, b, so, pr]
    coefs = [1, -1, -1, 1]
    contrast = sum(c * g.mean() for c, g in zip(coefs, groups))

    var_terms = [g.var(ddof=1) / len(g) for g in groups]
    se = np.sqrt(sum(v for v in var_terms))
    t_stat = contrast / se

    df = (sum(var_terms) ** 2) / sum(v ** 2 / (len(g) - 1) for v, g in zip(var_terms, groups))
    p = 2 * stats.t.sf(abs(t_stat), df)

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        resampled = [rng.choice(g, size=len(g), replace=True) for g in groups]
        boots[i] = sum(c * r.mean() for c, r in zip(coefs, resampled))
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])

    print(f"  contrast (bs - b) - (so - pr) = {contrast:+.3f}")
    print(f"  Welch-Satterthwaite: t={t_stat:.3f}, df={df:.1f}, p={p:.4f}")
    print(f"  95% bootstrap CI: [{ci_lo:+.3f}, {ci_hi:+.3f}]")
    return dict(comparison="interaction_evolution_x_social", contrast=contrast, t_stat=t_stat, df=df, p=p,
                ci_lo=ci_lo, ci_hi=ci_hi)


def main():
    pure_rl = load_per_seed_summary(BALDWIN_RESULTS_DIR, "pure_rl")
    pure_ec = load_per_seed_summary(BALDWIN_RESULTS_DIR, "pure_ec")
    baldwin = load_per_seed_summary(BALDWIN_RESULTS_DIR, "baldwin")
    baldwin_social = load_per_seed_summary(BALDWIN_RESULTS_DIR, "baldwin_social")
    social_only = load_per_seed_summary(SOCIAL_ONLY_RESULTS_DIR, "social_only")

    print("=" * 70)
    print("2x2 cell means (mean of last 20% of env-step budget, best_fitness):")
    print(f"  no evolution, no social  (pure_rl)        n={len(pure_rl):2d}  mean={pure_rl.mean():.3f}  sd={pure_rl.std(ddof=1):.3f}")
    print(f"  no evolution, social     (social_only)    n={len(social_only):2d}  mean={social_only.mean():.3f}  sd={social_only.std(ddof=1):.3f}")
    print(f"  evolution,    no social  (baldwin)        n={len(baldwin):2d}  mean={baldwin.mean():.3f}  sd={baldwin.std(ddof=1):.3f}")
    print(f"  evolution,    social     (baldwin_social) n={len(baldwin_social):2d}  mean={baldwin_social.mean():.3f}  sd={baldwin_social.std(ddof=1):.3f}")

    print("\n" + "=" * 70)
    print("Main effect of imitation, WITHOUT evolution:")
    r1 = report_pair("social_only", social_only, "pure_rl", pure_rl)

    print("\n" + "=" * 70)
    print("Main effect of imitation, WITH evolution (H2, repeated from report.tex):")
    r2 = report_pair("baldwin_social", baldwin_social, "baldwin", baldwin)

    print("\n" + "=" * 70)
    print("Interaction: does evolution change imitation's benefit?")
    r3 = interaction_test(baldwin_social, baldwin, social_only, pure_rl)

    # Given the significant interaction above, a single averaged "main effect
    # of evolution" would be misleading -- report evolution's SIMPLE EFFECT
    # separately within each level of social, the standard move when an
    # interaction is present (Field, "Discovering Statistics").
    print("\n" + "=" * 70)
    print("Simple effect of evolution, WITHOUT social (baldwin vs pure_rl -- this is H1, restated here for symmetry):")
    r4 = report_pair("baldwin", baldwin, "pure_rl", pure_rl)

    print("\n" + "=" * 70)
    print("Simple effect of evolution, WITH social (baldwin_social vs social_only -- NEW):")
    r5 = report_pair("baldwin_social", baldwin_social, "social_only", social_only)

    print("\n" + "=" * 70)
    print("Does the full combo (evolution + individual RL + imitation) beat evolution alone?")
    r6 = report_pair("baldwin_social", baldwin_social, "pure_ec", pure_ec)

    out_rows = [r1, r2, r3, r4, r5, r6]
    pd.DataFrame(out_rows).to_csv(os.path.join(SOCIAL_ONLY_RESULTS_DIR, "stats_2x2.csv"), index=False)
    print(f"\nsaved {os.path.join(SOCIAL_ONLY_RESULTS_DIR, 'stats_2x2.csv')}")


if __name__ == "__main__":
    main()
