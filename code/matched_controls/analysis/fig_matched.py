# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Figure: every condition under a matched evaluation protocol (per-seed mean best fitness, last 20% of budget)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matched_stats import SRC, per_seed

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
ORDER = [("pure_rl", "PPO, 1 lineage\n(published protocol)", "#b9b9b9", "published"),
         ("rl_pop", "PPO, 20 lineages", "#2a78d6", "nosel"),
         ("social_only", "PPO + imitation,\n20 lineages", "#2a78d6", "nosel"),
         ("pure_ec", "Selection only\n(published protocol)", "#b9b9b9", "published"),
         ("ec_matched", "Selection only", "#eb6834", "sel"),
         ("baldwin", "Selection + PPO\n(Baldwin)", "#eb6834", "sel"),
         ("baldwin_social", "Selection + PPO\n+ imitation", "#eb6834", "sel"),
         ("evo_imitation_only", "Selection +\nimitation only", "#eb6834", "sel")]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True, gridspec_kw=dict(width_ratios=[8, 7]))
rng = np.random.default_rng(0)
for ax, reg in zip(axes, ["cyclic", "stationary"]):
    items = [o for o in ORDER if o[0] in SRC[reg]]
    for i, (k, lab, col, grp) in enumerate(items):
        v = per_seed(SRC[reg][k])
        m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=7, color=col, alpha=0.35, linewidths=0)
        ax.errorbar(i, m, yerr=1.96 * se, fmt="o", color="#222222" if grp != "published" else "#8a8a8a",
                    ms=5, capsize=3, lw=1.4, mfc=col if grp != "published" else "white")
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([o[1] for o in items], rotation=90, fontsize=7.5)
    ax.set_title("Shifting co-player (T=50)" if reg == "cyclic" else "Stationary co-player", fontsize=9, loc="left")
    ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
axes[0].set_ylabel("fitness (per-seed mean of best,\nlast 20% of budget)")
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in
     [("#eb6834", "with selection"), ("#2a78d6", "no selection, 20 lineages"), ("#b9b9b9", "published (unmatched) protocol")]]
fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.55, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.95))
os.makedirs("figures", exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(f"figures/fig_matched.{ext}", dpi=200, bbox_inches="tight")
