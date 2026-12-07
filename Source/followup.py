"""
Follow-up analyses for the CartPole FEP pilot (run after fep_experiment.py).

1. Paired analysis of the positional constraint (exact McNemar) on the original wide set.
2. Episode-level infection / action-change counts from the raw step labels.
3. Do correct and faulty runs converge (dynamical absorption) or take different paths
   to the same return? State gap over time, max |x|, first violation step.
4. Why F1 episodes end early.
5. Calibration of mu_act (probability the action is unchanged under a fault model),
   against trivial baselines.
6. Independent validation: fresh initial states, threshold fixed in advance (|x| <= 1.6).
"""
import numpy as np, pandas as pd, torch
from scipy.stats import binomtest, rankdata
from scipy.special import ndtr

src = open("fep_experiment.py").read().split("# ---------------------------------------------------------------- 1. reference")[0]
exec(src)  # loads REF, QNET, FAULTS, DISTS, run(), init_states(), auc(), constants
rng = np.random.default_rng(7)
out = {}

def mcnemar(c_ok, f_ok):
    c_ok, f_ok = np.asarray(c_ok, bool), np.asarray(f_ok, bool)
    only_f = int((c_ok & ~f_ok).sum()); only_c = int((~c_ok & f_ok).sum())
    both = int((~c_ok & ~f_ok).sum()); neither = int((c_ok & f_ok).sum())
    n = only_f + only_c
    p = binomtest(only_f, n, 0.5).pvalue if n else 1.0
    return dict(only_faulty_violates=only_f, only_correct_violates=only_c, both_violate=both,
                neither_violates=neither, exact_mcnemar_p=p)

def paired_runs(inits, fault):
    rows = []
    for i, s in enumerate(inits):
        rc, retc, okc = run(s); rf, retf, okf = run(s, fault)
        xc = np.stack([r["obs"] for r in rc]); xf = np.stack([r["obs"] for r in rf])
        T = min(len(xc), len(xf))
        gap = np.abs(xc[:T] - xf[:T])                       # state gap, same time step
        viol_f = np.where(np.abs(xf[:, 0]) > X_LIMIT)[0]; viol_c = np.where(np.abs(xc[:, 0]) > X_LIMIT)[0]
        last = xf[-1]
        rows.append(dict(ep=i, ret_c=retc, ret_f=retf, ok_c=okc, ok_f=okf,
                         maxx_c=np.abs(xc[:, 0]).max(), maxx_f=np.abs(xf[:, 0]).max(),
                         first_viol_f=int(viol_f[0]) if len(viol_f) else -1,
                         first_viol_c=int(viol_c[0]) if len(viol_c) else -1,
                         gap_x_t100=gap[min(100, T-1), 0], gap_x_end=gap[T-1, 0], gap_x_max=gap[:, 0].max(),
                         gap_theta_end=gap[T-1, 2], len_c=len(xc), len_f=len(xf),
                         f_end_angle=abs(last[2]) > 0.2, f_end_pos=abs(last[0]) > 2.3))
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- 1 + 3 + 4: paired runs on the original sets
paired = {}
for dname, inits in DISTS.items():
    for fname, (fault, _) in FAULTS.items():
        df = paired_runs(inits, fault); df["fault"] = fname; df["dist"] = dname
        paired[(fname, dname)] = df
allp = pd.concat(paired.values())
allp.to_csv("followup_paired_episodes.csv", index=False)

summary = []
for (fname, dname), df in paired.items():
    m = mcnemar(df.ok_c, df.ok_f)
    summary.append(dict(fault=fname, dist=dname, **m,
        same_return=(df.ret_c == df.ret_f).mean(),
        median_maxx_c=df.maxx_c.median(), median_maxx_f=df.maxx_f.median(),
        median_gap_x_end=df.gap_x_end.median(), median_gap_x_max=df.gap_x_max.median(),
        share_gap_x_end_below_0_05=(df.gap_x_end < 0.05).mean(),
        median_first_viol_f=df.loc[df.first_viol_f >= 0, "first_viol_f"].median() if (df.first_viol_f >= 0).any() else np.nan,
        median_len_f=df.len_f.median(), f_ends_by_angle=df.f_end_angle.mean()))
summ = pd.DataFrame(summary)

# ---------------------------------------------------------------- 2: episode-level infection from raw step labels
st = pd.read_csv("labels_per_step.csv.gz")
epi = st.groupby(["fault", "dist", "ep"]).agg(inf=("inf_P0", "any"), act=("prop_P2", "any"),
                                               inf_share=("inf_P0", "mean")).reset_index()
epi_s = epi.groupby(["fault", "dist"]).agg(episodes=("ep", "size"), infected_episodes=("inf", "sum"),
                                            episodes_with_action_change=("act", "sum"),
                                            min_share_infected_steps=("inf_share", "min")).reset_index()

# ---------------------------------------------------------------- 5: calibration of mu_act
def q_margin(x):
    with torch.no_grad():
        q = QNET(torch.as_tensor(x, dtype=torch.float32)).numpy()
    return q[:, 1] - q[:, 0]

def grad_margin(x):
    xt = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    q = QNET(xt); m = q[:, 1] - q[:, 0]
    g, = torch.autograd.grad(m.sum(), xt)
    return m.detach().numpy(), g.numpy()

def mu_mc(x, sampler, K=100):
    """Monte Carlo P(action unchanged) for each row of x under perturbations from sampler(n)."""
    m0 = np.sign(q_margin(x)); same = np.zeros(len(x))
    for _ in range(K):
        same += np.sign(q_margin(x + sampler(len(x)))) == m0
    return same / K

def brier(p, y): return float(np.mean((p - y) ** 2))

sd_feat = np.concatenate([np.stack([r["obs"] for r in rows]) for rows, _, _ in [run(s) for s in DISTS["wide"][:30]]]).std(0)
cal = []
for fname, (fault, feat) in FAULTS.items():
    s = st[(st.fault == fname) & (st.dist == "standard") & st.inf_P0].copy()
    # rebuild the SUT inputs and the true perturbation for a subsample of infected steps
    rows = []
    for ep_id, s0 in enumerate(DISTS["standard"]):
        rr, _, _ = run(s0, fault)
        for r in rr:
            if r["inf_P0"]:
                rows.append((r["xin_f"], r["obs"] - r["xin_f"], not r["prop_P2"]))
    idx = rng.choice(len(rows), size=min(3000, len(rows)), replace=False)
    X = np.stack([rows[i][0] for i in idx]); D = np.stack([rows[i][1] for i in idx])
    y = np.array([rows[i][2] for i in idx], float)          # 1 = masked at the action
    base = y.mean()
    # fault models (none sees the step's own true delta)
    rms_j = np.sqrt((D[:, feat] ** 2).mean())
    models = {
        "generic Gaussian, all features, sigma=0.1 sd": lambda n: rng.normal(0, 0.1 * sd_feat, size=(n, 4)),
        "Gaussian on faulty feature, oracle scale": lambda n: np.eye(4)[feat] * rng.normal(0, rms_j, size=(n, 1)),
        "resampled true deltas of this fault (oracle)": lambda n: D[rng.integers(0, len(D), n)],
    }
    for mname, sampler in models.items():
        p = mu_mc(X, sampler)
        cal.append(dict(fault=fname, fault_model=mname, observed_masked=base, predicted_masked=p.mean(),
                        brier=brier(p, y), brier_always_masked=brier(np.ones_like(y), y),
                        brier_constant_base_rate=brier(np.full_like(y, base), y),
                        auc=auc(p, y)))
    # linear (Phi) approximation for the oracle-scale Gaussian, vs its Monte Carlo value
    m, g = grad_margin(X)
    p_lin = ndtr(np.abs(m) / (np.abs(g[:, feat]) * rms_j + 1e-12))
    p_mc = mu_mc(X, models["Gaussian on faulty feature, oracle scale"])
    cal.append(dict(fault=fname, fault_model="linear Phi approx. of oracle-scale Gaussian",
                    observed_masked=base, predicted_masked=p_lin.mean(), brier=brier(p_lin, y),
                    brier_always_masked=brier(np.ones_like(y), y), brier_constant_base_rate=brier(np.full_like(y, base), y),
                    auc=auc(p_lin, y), mean_abs_diff_to_mc=float(np.abs(p_lin - p_mc).mean())))
calib = pd.DataFrame(cal)

# first-order rule vs trivial "action never changes" baseline (from the main run)
pr = pd.read_csv("results_steps.csv")
pr["trivial_no_change_accuracy"] = pr.P_mask_action_given_infected
fo = pr[["fault", "dist", "first_order_agreement", "trivial_no_change_accuracy"]]

# ---------------------------------------------------------------- 6: independent validation, fresh states
val_inits = init_states("wide", 200, 2026)        # seed never used before; threshold fixed at 1.6
val = []
for fname, (fault, _) in FAULTS.items():
    df = paired_runs(val_inits, fault)
    val.append(dict(fault=fname, n=len(df), success_c=(df.ret_c >= MAX_T).mean(), success_f=(df.ret_f >= MAX_T).mean(),
                    same_return=(df.ret_c == df.ret_f).mean(), ok_c=df.ok_c.mean(), ok_f=df.ok_f.mean(),
                    **mcnemar(df.ok_c, df.ok_f)))
valid = pd.DataFrame(val)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
for name, d in [("paired summary", summ), ("episode-level labels", epi_s), ("mu_act calibration", calib),
                ("first-order vs trivial", fo), ("independent validation (200 fresh wide starts)", valid)]:
    print(f"\n=== {name} ===\n" + d.round(4).to_string(index=False))
    d.to_csv("followup_" + name.split(" (")[0].replace(" ", "_").replace("-", "_") + ".csv", index=False)
