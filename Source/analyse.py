"""Confidence intervals, the paired (McNemar) test and the figure for the FEP pilot.
Run after fep_experiment.py and followup.py."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import binomtest
from statsmodels.stats.proportion import proportion_confint as ci  # Wilson

ep = pd.read_csv("results_episodes.csv"); rp = pd.read_csv("results_replicas.csv")
st = pd.read_csv("labels_per_step.csv.gz")
N = 100
out = []
for _, r in ep.iterrows():
    k = round(r.property_ok * N); lo, hi = ci(k, N, method="wilson")
    out.append(f"{r.fault:32s} {r.dist:8s} success={r.success:.2f} property={r.property_ok:.2f} [{lo:.2f},{hi:.2f}]")
print("\n".join(out))
# Paired analysis (each faulty run has a correct run from the same start): exact McNemar
pe = pd.read_csv("followup_paired_episodes.csv")
for fault in ["F3 position +0.3"]:
    d = pe[(pe.fault == fault) & (pe.dist == "wide")]
    only_f = int((d.ok_c & ~d.ok_f).sum()); only_c = int((~d.ok_c & d.ok_f).sum())
    both = int((~d.ok_c & ~d.ok_f).sum())
    p = binomtest(only_f, only_f + only_c, 0.5).pvalue
    print(f"{fault}, wide: only faulty violates={only_f}, only correct={only_c}, both={both}, exact McNemar p={p:.2e}")

rate = st.groupby(["dist", "fault"]).prop_P2.mean().unstack(0)
print("\nper-step action change vs correct pipeline (all SUT steps):\n", rate.round(3))
print("\nreplica disagreement:\n", rp.pivot(index="replica", columns="dist", values="step_action_disagreement").round(3))

# Figure: per-step action difference, standard test distribution
fl = rate["standard"].sort_values()
rl = rp[rp.dist == "standard"].set_index("replica").step_action_disagreement.sort_values()
labels = list(fl.index) + [f"replica {s.replace('best_seed','seed ').replace('dqn_seed0','seed 0')}" for s in rl.index]
vals = list(fl.values) + list(rl.values)
cols = ["#257de0"]*len(fl) + ["#f47230"]*len(rl)
fig, ax = plt.subplots(figsize=(6.4, 4.3))
y = np.arange(len(vals))[::-1]
ax.barh(y, vals, color=cols, height=0.62, edgecolor="white", linewidth=1)
for yi, v in zip(y, vals):
    ax.text(v + 0.006, yi, f"{v*100:.0f}%", va="center", fontsize=7.5, color="#333")
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7.5)
ax.set_xlim(0, 0.6); ax.set_xlabel("Steps where the action differs from the reference agent", fontsize=8)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.tick_params(axis="x", labelsize=7.5)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.grid(axis="x", color="#e6e6e6", linewidth=0.6); ax.set_axisbelow(True)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#257de0", label="Same weights, injected fault (vs. its own correct pipeline)"),
                   Patch(color="#f47230", label="Independently trained, fault-free (vs. reference)")],
          fontsize=7, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1, frameon=False)
fig.tight_layout(); fig.savefig("fig_action_difference.pdf"); fig.savefig("fig_action_difference.png", dpi=150)
