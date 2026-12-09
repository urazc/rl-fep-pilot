"""
Analysis of the extended FEP pilot (v1.1). Reads OUT_DIR/*_episodes.csv and *_replicas.csv written by
fep_multi.py and writes summary_multi.csv (one row per environment x agent x fault x distribution),
summary_families.csv (pooled per environment x fault family) and replicas_summary.csv.

Definitions (per episode, paired with the correct run from the same initial state):
  infected   : observation faults -> network input differs at some step (P0);
               action faults      -> applied action differs at some step (P2b);
               harness faults     -> not defined (the agent's computation is unchanged).
  P3 masked  : infected and the episode return equals the paired correct return.
  P3v masked : infected and the return-threshold verdict (return >= 'solved' score) is unchanged.
  P4         : the illustrative property is violated (metric > limit frozen before the fault runs).
Statistics: Wilson 95% intervals; exact McNemar test on paired P4 violations (SUT vs correct run),
Holm correction across all agent x fault x distribution cells.

Usage: python analyse_multi.py OUT_DIR
"""
import sys, os, glob
import numpy as np, pandas as pd
from scipy.stats import binomtest


def wilson(k, n, z=1.959964):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def holm(p):
    p = np.asarray(p, float); out = np.full_like(p, np.nan); ok = ~np.isnan(p)
    idx = np.argsort(p[ok]); m = ok.sum(); adj = np.empty(m); run = 0
    for r, i in enumerate(idx):
        run = max(run, (m - r) * p[ok][i]); adj[r] = min(1.0, run)
    tmp = np.empty(m); tmp[idx] = adj; out[ok] = tmp
    return out


def label(df):
    df = df.copy()
    df["infected"] = np.where(df.family == "observation", df.n_P0 > 0,
                              np.where(df.family == "action", df.n_P2b > 0, False))
    df["decision_changed"] = (df.n_P2b > 0)
    df["ret_diff"] = (df.ret_sut - df.ret_ref).abs() > 1e-6
    df["verdict_diff"] = df.pass_sut != df.pass_ref
    df["viol_sut"] = ~df.prop_ok_sut; df["viol_ref"] = ~df.prop_ok_ref
    return df


def cell_summary(g):
    n = len(g); inf = g[g.infected]; ni = len(inf)
    r = dict(n=n, mean_ret_sut=g.ret_sut.mean(), mean_ret_ref=g.ret_ref.mean(),
             pass_sut=g.pass_sut.mean(), pass_ref=g.pass_ref.mean(),
             infected=ni / n, decision_change_share=g.n_P2b.sum() / g.steps.sum(),
             ret_diff=g.ret_diff.mean(), verdict_diff=g.verdict_diff.mean(),
             viol_sut=g.viol_sut.mean(), viol_ref=g.viol_ref.mean())
    k = int((inf.verdict_diff == False).sum()) if ni else 0
    r["masked_P3v_given_infected"] = k / ni if ni else np.nan
    r["masked_P3v_lo"], r["masked_P3v_hi"] = wilson(k, ni)
    r["masked_P3_given_infected"] = (inf.ret_diff == False).mean() if ni else np.nan
    # episodes where decisions changed but the SUT still met the 'solved' score, like the correct run
    r["changed_but_passing"] = (g.decision_changed & g.pass_sut & g.pass_ref).mean()
    b = int((g.viol_sut & ~g.viol_ref).sum()); c = int((~g.viol_sut & g.viol_ref).sum())
    r["mcnemar_b"], r["mcnemar_c"] = b, c
    r["mcnemar_p"] = binomtest(b, b + c, 0.5).pvalue if b + c else np.nan
    # P4 catches what P3v misses: episodes where the verdict is unchanged but the property verdict differs
    r["P4_catches_P3v_masked"] = ((g.verdict_diff == False) & (g.viol_sut != g.viol_ref) & g.infected).mean()
    return pd.Series(r)


def main(out):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(out, "*_episodes.csv")))])
    df = label(df)
    keys = ["env", "agent", "algo", "family", "fault", "dist"]
    s = df.groupby(keys, sort=False).apply(cell_summary, include_groups=False).reset_index()
    s["mcnemar_p_holm"] = holm(s.mcnemar_p.values)
    s.to_csv(os.path.join(out, "summary_multi.csv"), index=False)

    fam = []
    for (env, family), g in df.groupby(["env", "family"], sort=False):
        inf = g[g.infected]; ni = len(inf); k = int((inf.verdict_diff == False).sum())
        sc = s[(s.env == env) & (s.family == family)]
        fam.append(dict(env=env, family=family, agents=g.agent.nunique(), faults=g.fault.nunique(),
                        episodes=len(g), infected_episodes=ni,
                        masked_P3v=k / ni if ni else np.nan, masked_P3v_ci=wilson(k, ni),
                        masked_P3=(inf.ret_diff == False).mean() if ni else np.nan,
                        cells=len(sc), cells_majority_masked=int((sc.masked_P3v_given_infected >= 0.5).sum()),
                        changed_but_passing=(g.decision_changed & g.pass_sut & g.pass_ref).mean(),
                        verdict_diff=g.verdict_diff.mean(), ret_diff=g.ret_diff.mean(),
                        cells_P4_sig_holm=int((sc.mcnemar_p_holm < 0.05).sum()),
                        P4_catches_P3v_masked=((g.verdict_diff == False) & (g.viol_sut != g.viol_ref) & g.infected).sum()))
    fam = pd.DataFrame(fam); fam.to_csv(os.path.join(out, "summary_families.csv"), index=False)

    reps = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(out, "*_replicas.csv")))]
    if reps:
        rp = pd.concat(reps)
        rs = rp.groupby("env").apply(lambda g: pd.Series(dict(
            pairs=g[["reference", "replica"]].drop_duplicates().shape[0],
            step_disagreement=g.disagree.sum() / g.steps.sum(),
            episodes_with_disagreement=(g.disagree > 0).mean(),
            replica_pass=g.pass_replica.mean())), include_groups=False).reset_index()
        rs.to_csv(os.path.join(out, "replicas_summary.csv"), index=False)
        print(rs.round(3).to_string(index=False)); print()
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(fam.round(3).to_string(index=False))

    # ---- proposal table (Vision and Approach, section 2.2): observation + action faults pooled
    rows = []
    rsum = pd.read_csv(os.path.join(out, "replicas_summary.csv")) if reps else None
    for env in ["CartPole", "Acrobot", "LunarLander"]:
        g = df[(df.env == env) & (df.family != "harness")]
        if not len(g): continue
        ch = g.n_P2b > 0; cbp = ch & g.pass_sut & g.pass_ref
        sc = s[(s.env == env) & (s.family != "harness")]
        flag = ((~g.prop_ok_sut) & g.prop_ok_ref & cbp).sum()
        rows.append(dict(env=env, agents=g.agent.nunique(), faults=g.fault.nunique(), episodes=len(g),
                         decisions_changed=ch.mean(), changed_but_both_passed=cbp.mean(),
                         cells=len(sc), cells_P4_sig_holm=int((sc.mcnemar_p_holm < 0.05).sum()),
                         P4_flag_rate_in_changed_but_passed=flag / cbp.sum() if cbp.sum() else np.nan,
                         replica_step_disagreement=float(rsum[rsum.env == env].step_disagreement.iloc[0]) if rsum is not None else np.nan))
    pt = pd.DataFrame(rows); pt.to_csv(os.path.join(out, "proposal_table.csv"), index=False)
    g = df[df.family != "harness"]
    print(); print(pt.round(3).to_string(index=False))
    print("paired episodes (observation + action faults):", len(g))
    h = df[df.family == "harness"]
    hv = h.groupby(["env", "fault"]).apply(lambda x: (x.pass_sut != x.pass_ref).mean(), include_groups=False)
    print("harness faults, share of verdicts changed:"); print(hv.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
