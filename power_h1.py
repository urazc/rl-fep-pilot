"""
Provisional figures for the evaluation design, from the v1.1 pilot (RESULTS_DIR/summary_multi.csv).

1. Agents per configuration: for each environment x fault (observation and action faults), the spread across
   agents of the share of episodes 'changed yet both runs solved'. The number of agents needed for a 95%
   confidence half-width of 0.10 on a fault's mean rate is ceil((1.96 sd / 0.10)^2), at least 3.
2. H1a (provisional): rank agreement between algorithms in the per-fault masking rate (Spearman rho), within
   each environment that has more than one algorithm (DQN = mean over its seeds).
3. H1b (provisional): share of agent x fault pairs whose return verdict never changed on standard starts
   but changed in at least 10% of wide starts.
Usage: python power_h1.py RESULTS_DIR
"""
import sys, os, json, math, itertools
import numpy as np, pandas as pd
from scipy.stats import spearmanr


def main(out):
    s = pd.read_csv(os.path.join(out, "summary_multi.csv")); s = s[s.family != "harness"]
    a = s.groupby(["env", "fault", "agent", "algo"]).changed_but_passing.mean().reset_index()
    sd = a.groupby(["env", "fault"]).changed_but_passing.std().reset_index(name="sd")
    sd["agents_needed"] = sd.sd.apply(lambda v: max(3, math.ceil((1.96 * v / 0.10) ** 2)) if v == v else np.nan)
    p = sd.groupby("env").agents_needed.agg(["median", lambda x: x.quantile(0.9), "max"])
    p.columns = ["median", "p90", "max"]
    res = {"agents_needed": p.to_dict(orient="index")}
    rho = {}
    for env, g in a.groupby("env"):
        m = g.groupby(["fault", "algo"]).changed_but_passing.mean().unstack()
        if m.shape[1] < 2: continue
        rho[env] = {f"{x}-{y}": round(float(spearmanr(m[x], m[y]).statistic), 3) for x, y in itertools.combinations(m.columns, 2)}
    res["h1a_spearman_between_algorithms"] = rho
    w = s.pivot_table(index=["env", "agent", "fault"], columns="dist", values="verdict_diff")
    h1b = ((w.standard == 0) & (w.wide >= 0.10)).groupby("env").agg(["sum", "size"])
    res["h1b_masked_standard_visible_wide"] = {e: f"{int(r['sum'])} of {int(r['size'])}" for e, r in h1b.iterrows()}
    json.dump(res, open(os.path.join(out, "power_h1.json"), "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
