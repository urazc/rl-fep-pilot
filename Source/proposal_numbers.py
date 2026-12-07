"""
Print every pilot number quoted in the EPSRC Vision and Approach draft, computed from the archived results.
Run after run_all.sh (or with the archived CSV files). Each line names the section of the proposal it supports.
"""
import pandas as pd
from scipy.stats import binomtest

ep = pd.read_csv("results_episodes.csv")
st = pd.read_csv("labels_per_step.csv.gz")
pe = pd.read_csv("followup_paired_episodes.csv")
rp = pd.read_csv("results_replicas.csv")
val = pd.read_csv("followup_independent_validation.csv")
cal = pd.read_csv("followup_mu_act_calibration.csv")

def row(fault, dist):
    return ep[(ep.fault == fault) & (ep.dist == dist)].iloc[0]

print("== Section 2.2 table: success (return 500), constraint |x|<=1.6, steps with action changed ==")
for f in ["none (correct)", "F2 angle sign if |theta|<0.02", "F3 position +0.3", "F4 ang. velocity x0.7", "F5 stale cart velocity"]:
    s, w = row(f, "standard"), row(f, "wide")
    chg = st[(st.fault == f) & (st.dist == "standard")].prop_P2.mean() if f != "none (correct)" else float("nan")
    print(f"{f:32s} return500 std {s.success:.0%}  wide {w.success:.0%}  constraint wide {w.property_ok:.0%}  action changed {chg:.0%}")

print("\n== Section 1.1 / 2.2: F3 paired analysis, wide starts ==")
d = pe[(pe.fault == "F3 position +0.3") & (pe.dist == "wide")]
only_f = int((d.ok_c & ~d.ok_f).sum()); only_c = int((~d.ok_c & d.ok_f).sum())
print(f"only faulty violates {only_f}, only correct {only_c}, both {int((~d.ok_c & ~d.ok_f).sum())}, "
      f"exact McNemar p = {binomtest(only_f, only_f + only_c, 0.5).pvalue:.1e}; same return in {(d.ret_c == d.ret_f).mean():.0%} of pairs")

print("\n== Section 2.2: independent validation, 200 fresh wide starts ==")
for _, r in val.iterrows():
    print(f"{r.fault:32s} only faulty {r.only_faulty_violates:3d}  only correct {r.only_correct_violates:3d}  p = {r.exact_mcnemar_p:.1e}  same return {r.same_return:.1%}")

print("\n== Section 2.2: faults not shown in the table fail within the horizon ==")
for f in ["F1 angle sign", "F6 position clipped to 0.3"]:
    x = pe[(pe.fault == f) & (pe.dist == "standard")]
    print(f"{f:32s} median episode length {x.len_f.median():.0f} steps")

print("\n== Section 2.2: calibration of the action-masking estimate (AUC, Brier) ==")
g = cal[cal.fault_model.str.startswith("generic")]
print("generic model worse than constant baseline (Brier) for all faults:", bool((g.brier > g.brier_constant_base_rate).all()))
o = cal[cal.fault_model.str.contains("oracle scale") & ~cal.fault_model.str.startswith("linear")]
print(f"oracle feature + scale: max AUC {o.auc.max():.2f} ({o.loc[o.auc.idxmax(), 'fault']})")

print("\n== Section 2.1 / Figure 2: action differences ==")
r = rp[rp.dist == "standard"].step_action_disagreement
print(f"fault-free replicas vs reference: {r.min():.0%}-{r.max():.0%} of steps")
for f, v in st[st.dist == "standard"].groupby("fault").prop_P2.mean().sort_values().items():
    print(f"  {f:32s} {v:.1%}")

print("\n== Pilot note: infected steps where the Q-vector changed by <= 1e-6 ==")
inf = st[st.inf_P0]
print(f"{int((~inf.inf_P1).sum())} of {len(inf):,} infected steps")
