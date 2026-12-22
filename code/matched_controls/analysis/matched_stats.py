# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Matched-control statistics: per-seed mean of best fitness over the last 20% of the env-step budget."""
import glob, os
import numpy as np, pandas as pd
from scipy import stats

C = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
B = os.path.join(C, "matched_controls", "results")
SRC = {"cyclic": {"pure_rl": f"{C}/baldwin/results/pure_rl_cyclic", "pure_ec": f"{C}/baldwin/results/pure_ec_cyclic",
                  "baldwin": f"{C}/baldwin/results/baldwin_cyclic", "baldwin_social": f"{C}/baldwin/results/baldwin_social_cyclic",
                  "social_only": f"{C}/social_only/results/social_only_cyclic",
                  "evo_imitation_only": f"{C}/evo_imitation_only/results/evo_imitation_only_cyclic",
                  "ec_matched": f"{B}/ec_matched_cyclic", "rl_pop": f"{B}/rl_pop_cyclic"},
       "stationary": {"pure_rl": f"{C}/baldwin/results_baseline/pure_rl_stationary", "pure_ec": f"{C}/baldwin/results_baseline/pure_ec_stationary",
                      "baldwin": f"{C}/baldwin/results_baseline/baldwin_stationary",
                      "baldwin_social": f"{C}/baldwin/results_baseline/baldwin_social_stationary",
                      "social_only": f"{C}/social_only/results_baseline/social_only_stationary",
                      "ec_matched": f"{B}/ec_matched_stationary", "rl_pop": f"{B}/rl_pop_stationary"}}


def per_seed(prefix):
    v = []
    for f in sorted(glob.glob(prefix + "_seed*_generations.csv")):
        g = pd.read_csv(f)
        v.append(g[g.env_steps > g.env_steps.max() * 0.8].best_fitness.mean())
    return np.array(v)


def d(a, b):
    return (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)


def cmp(a, b):
    t = stats.ttest_ind(a, b, equal_var=False)
    return f"{a.mean():6.2f}±{a.std(ddof=1):5.2f} vs {b.mean():6.2f}±{b.std(ddof=1):5.2f}  d={d(a,b):+.2f}  Welch p={t.pvalue:.3g}  MW p={stats.mannwhitneyu(a,b).pvalue:.3g}"


def contrast(a1, a0, b1, b0):
    est = (a1.mean() - a0.mean()) - (b1.mean() - b0.mean())
    vs = [x.var(ddof=1) / len(x) for x in (a1, a0, b1, b0)]
    se = np.sqrt(sum(vs)); df = sum(vs) ** 2 / sum(v ** 2 / (len(x) - 1) for v, x in zip(vs, (a1, a0, b1, b0)))
    t = est / se
    return f"contrast={est:+.2f}  t={t:.2f}  df={df:.1f}  p={2*stats.t.sf(abs(t), df):.3g}"


for reg, src in SRC.items():
    S = {k: per_seed(v) for k, v in src.items()}
    print(f"== {reg}: n =", {k: len(v) for k, v in S.items()})
    for a, b in [("baldwin", "ec_matched"), ("baldwin_social", "ec_matched"), ("evo_imitation_only", "ec_matched"),
                 ("pure_ec", "ec_matched"), ("baldwin", "pure_ec"), ("social_only", "rl_pop"), ("social_only", "pure_rl"),
                 ("rl_pop", "pure_rl"), ("baldwin_social", "baldwin"), ("ec_matched", "rl_pop"), ("baldwin", "pure_rl")]:
        if a in S and b in S and len(S[a]) and len(S[b]):
            print(f"  {a:>18s} vs {b:<11s} {cmp(S[a], S[b])}")
    print("  interaction, published (pure_rl baseline):", contrast(S["baldwin_social"], S["baldwin"], S["social_only"], S["pure_rl"]))
    print("  interaction, matched   (rl_pop baseline): ", contrast(S["baldwin_social"], S["baldwin"], S["social_only"], S["rl_pop"]))
