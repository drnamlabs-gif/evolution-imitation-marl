# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Which lifetime mechanism matters under evolution? Compares the 4-level
picture: pure_ec (no lifetime learning) -> evo_imitation_only (imitation
ONLY, no own RL) -> baldwin (individual RL only) -> baldwin_social (RL +
imitation). Same unit of analysis as ../social_only/analyze_2x2.py: one
per-seed summary value (mean of the last 20% of env-step budget), n=30."""

import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

BALDWIN_RESULTS_DIR = os.path.join("..", "baldwin", "results")
HERE_RESULTS_DIR = "results"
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


def main():
    pure_ec = load_per_seed_summary(BALDWIN_RESULTS_DIR, "pure_ec")
    baldwin = load_per_seed_summary(BALDWIN_RESULTS_DIR, "baldwin")
    baldwin_social = load_per_seed_summary(BALDWIN_RESULTS_DIR, "baldwin_social")
    evo_io = load_per_seed_summary(HERE_RESULTS_DIR, "evo_imitation_only")

    print("=" * 70)
    print("Mechanism ladder under evolution (mean of last 20% of env-step budget):")
    print(f"  pure_ec (no lifetime learning)        n={len(pure_ec):2d}  mean={pure_ec.mean():.3f}  sd={pure_ec.std(ddof=1):.3f}")
    print(f"  evo_imitation_only (imitation ONLY)   n={len(evo_io):2d}  mean={evo_io.mean():.3f}  sd={evo_io.std(ddof=1):.3f}")
    print(f"  baldwin (individual RL only)          n={len(baldwin):2d}  mean={baldwin.mean():.3f}  sd={baldwin.std(ddof=1):.3f}")
    print(f"  baldwin_social (RL + imitation)        n={len(baldwin_social):2d}  mean={baldwin_social.mean():.3f}  sd={baldwin_social.std(ddof=1):.3f}")

    print("\n" + "=" * 70)
    print("Does pure imitation (no own RL) beat having no lifetime learning at all?")
    r1 = report_pair("evo_imitation_only", evo_io, "pure_ec", pure_ec)

    print("\n" + "=" * 70)
    print("Does pure imitation (no own RL) match individual RL?")
    r2 = report_pair("evo_imitation_only", evo_io, "baldwin", baldwin)

    print("\n" + "=" * 70)
    print("Does pure imitation (no own RL) match the full combo?")
    r3 = report_pair("evo_imitation_only", evo_io, "baldwin_social", baldwin_social)

    pd.DataFrame([r1, r2, r3]).to_csv(os.path.join(HERE_RESULTS_DIR, "stats_mechanism.csv"), index=False)
    print(f"\nsaved {os.path.join(HERE_RESULTS_DIR, 'stats_mechanism.csv')}")


if __name__ == "__main__":
    main()
