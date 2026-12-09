"""
Figure for the extended pilot (v1.1): per fault, the share of episodes in which the agent's decisions
changed (applied action differed from the correct pipeline's at least once, P2b) yet the faulty and the
paired correct run both reached the 'solved' return. Bars: pooled over agents and both test
distributions; points: each agent x distribution cell (100 episodes). Harness faults are not shown.

Usage: python fig_multi.py OUT_DIR        (reads OUT_DIR/summary_multi.csv, writes OUT_DIR/fig_masked_by_return.png)
"""
import sys, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

out = sys.argv[1]
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
s = pd.read_csv(os.path.join(out, "summary_multi.csv"))
s = s[s.family != "harness"]
col = {"observation": "#1f5aa6", "action": "#c46f1a"}
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.3), sharex=True)
for k, (ax, env) in enumerate(zip(axes, ["CartPole", "Acrobot", "LunarLander"])):
    d = s[s.env == env]
    faults = list(dict.fromkeys(d.fault))
    for i, f in enumerate(faults):
        g = d[d.fault == f]; y = len(faults) - 1 - i
        pooled = (g.changed_but_passing * g.n).sum() / g.n.sum()
        c = col[g.family.iloc[0]]
        ax.barh(y, pooled, color=c, alpha=0.35, height=0.7)
        rng = np.random.default_rng(i)
        ax.scatter(g.changed_but_passing, y + rng.uniform(-0.18, 0.18, len(g)), s=7, color=c, lw=0, zorder=3, clip_on=False)
    ax.set_yticks(range(len(faults)))
    ax.set_yticklabels([f.split(" ", 1)[0] for f in faults][::-1])
    ax.set_title(f"{env} ({d.agent.nunique()} agents)", loc="left")
    ax.set_xlim(0, 1.03); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.margins(y=0.04)
    ax.text(-0.18, 1.02, "abc"[k], transform=ax.transAxes, fontweight="bold", fontsize=10)
axes[1].set_xlabel("Share of episodes in which decisions changed yet the faulty and the correct run both passed")
fig.legend(handles=[Patch(color=col["observation"], alpha=0.6, label="observation fault (O1–O6)"),
                    Patch(color=col["action"], alpha=0.6, label="action-decoding fault (A1–A3)")],
           loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04), frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(out, "fig_masked_by_return.png"))
