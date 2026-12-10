"""
WP2 feasibility check: can a state- and history-conditioned estimate predict, step by step, whether an
observation fault changes the agent's decision (P2a), better than a constant rate?

Fault model F (generic, per environment; the tester knows the fault CLASS, not the fault): for every input
feature j, an offset of +/-0.3 sd, a scale of x0.7, a sign flip, a stale value (previous observation) and a
stuck value (first observation of the episode), plus the swap of every pair of features.

Estimate at a state:   p(x) = share of perturbations f in F with argmax net(f(o)) != argmax net(o),
computed from the raw observation o, the previous and first observations, and the agent's network only.
Leave-one-fault-out: when scoring injected fault k, the perturbation that equals fault k is removed from F,
and every fitted quantity uses only the other faults of the same agent. Compared predictors:
  estimate  : p(x), calibrated by logistic regression on logit p
  margin    : the raw decision margin (top-1 minus top-2 network output), calibrated the same way
  learned   : logistic regression on p, the margin and the per-type shares (offset, scale, sign, stale, stuck, swap)
  constant  : the other faults' action-change rate

Scored on infected steps (network input differs), standard initial states, 50 episodes per agent and fault.
Usage: python predict_masking.py RESULTS_DIR        (uses RESULTS_DIR/agents and RESULTS_DIR/<env>_frozen.json)
"""
import sys, os, json, itertools
import numpy as np, pandas as pd, torch
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fep_multi as fm

N_EP = int(os.environ.get("N_EP_PRED", 50))


def auc(score, label):
    label = np.asarray(label, bool)
    if label.all() or (~label).all(): return np.nan
    r = rankdata(score); n1 = label.sum(); n0 = (~label).sum()
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_logistic(X, y, l2=1e-3, iters=60):
    """Logistic regression by Newton steps on standardised features; returns a predict function."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd]); w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30))); g = Z.T @ (y - p) - l2 * w
        H = (Z * (p * (1 - p))[:, None]).T @ Z + l2 * np.eye(len(w)); w += np.linalg.solve(H, g)
    return lambda Xn: 1 / (1 + np.exp(-np.clip(np.column_stack([np.ones(len(Xn)), (Xn - mu) / sd]) @ w, -30, 30)))


def perturbations(d, sigma):
    """List of (name, function(o, prev, first) -> o')."""
    P = []
    for j in range(d):
        P += [(f"offset+{j}", lambda o, p, f, j=j: _set(o, j, o[j] + 0.3 * sigma[j])),
              (f"offset-{j}", lambda o, p, f, j=j: _set(o, j, o[j] - 0.3 * sigma[j])),
              (f"scale{j}", lambda o, p, f, j=j: _set(o, j, 0.7 * o[j])),
              (f"sign{j}", lambda o, p, f, j=j: _set(o, j, -o[j])),
              (f"stale{j}", lambda o, p, f, j=j: _set(o, j, p[j])),
              (f"stuck{j}", lambda o, p, f, j=j: _set(o, j, f[j]))]
    for i, j in itertools.combinations(range(d), 2):
        P.append((f"swap{i}_{j}", lambda o, p, f, i=i, j=j: _swap(o, i, j)))
    return P


def _set(o, j, v): o = o.copy(); o[j] = v; return o
def _swap(o, i, j): o = o.copy(); o[i], o[j] = o[j], o[i]; return o


def actual_name(env, fault):
    F = fm.FEATURES[env]
    return {"O1": f"sign{F['sign']}", "O2": f"offset+{F['offset']}", "O3": f"scale{F['scale']}",
            "O4": f"stale{F['stale']}", "O5": f"stuck{F['stuck']}", "O6": f"swap{F['swap'][0]}_{F['swap'][1]}"}[fault[:2]]


def collect(task, ag, ofault, sigma, inits):
    rows = []
    for s in inits:
        o = task.reset(s); prev = o.copy(); first = o.copy()
        for t in range(task.max_t):
            xin = ofault(o, prev, first, sigma)
            q = ag.out(np.stack([o, xin])); a_c, a_f = int(q[0].argmax()), int(q[1].argmax())
            if np.abs(xin - o).max() > fm.TOL_IN:
                rows.append((o.copy(), prev.copy(), first.copy(), a_f != a_c))
            prev = o
            o, r, term = task.step(a_f)
            if term: break
    return rows


def main(out):
    res = []
    for env in ["CartPole", "Acrobot", "LunarLander"]:
        fr = json.load(open(os.path.join(out, f"{env}_frozen.json")))
        sigma = np.array(fr["sigma"], np.float32)
        T = fm.TASKS[env]; task = T()
        inits = task.init_states("standard", N_EP, fm.SEEDS["standard"])
        cands = {t: (a, p) for t, a, p in fm.candidates(env, os.path.join(out, "agents"), ".")}
        d = len(T.obs_names); P = perturbations(d, sigma); names = [n for n, _ in P]
        for tag in fr["agents"]:
            algo, path = cands[tag]; ag = fm.Agent(path, algo)
            per_fault = {}
            for fname, ofault in fm.obs_faults(env).items():
                rows = collect(task, ag, ofault, sigma, inits)
                if not rows: continue
                O = np.stack([r[0] for r in rows]); Pv = np.stack([r[1] for r in rows]); Fi = np.stack([r[2] for r in rows])
                y = np.array([r[3] for r in rows])
                a0 = ag.out(O).argmax(1)
                ch = np.zeros((len(O), len(P)), bool)
                for k, (n, f) in enumerate(P):
                    X = np.stack([f(o, p, fi) for o, p, fi in zip(O, Pv, Fi)])
                    ch[:, k] = ag.out(X).argmax(1) != a0
                margin = np.sort(ag.out(O), 1); margin = margin[:, -1] - margin[:, -2]
                per_fault[fname] = dict(y=y, ch=ch, margin=margin)
            types = ["offset", "scale", "sign", "stale", "stuck", "swap"]
            def feats(k, D):
                keep = np.array([n != actual_name(env, k) for n in names])
                p = D["ch"][:, keep].mean(1)
                per_type = [D["ch"][:, keep & np.array([n.startswith(t) for n in names])].mean(1) for t in types]
                return p, np.column_stack([p, D["margin"]] + per_type)
            for fname, D in per_fault.items():
                others = [k for k in per_fault if k != fname]
                if not others: continue
                p, X = feats(fname, D); y = D["y"].astype(float)
                Fo = [feats(k, per_fault[k]) for k in others]
                p_o = np.concatenate([f[0] for f in Fo]); X_o = np.concatenate([f[1] for f in Fo])
                y_o = np.concatenate([per_fault[k]["y"] for k in others]).astype(float)
                lg = lambda v: np.log(np.clip(v, 1e-3, 1 - 1e-3) / (1 - np.clip(v, 1e-3, 1 - 1e-3)))
                cal_est = fit_logistic(lg(p_o)[:, None], y_o)(lg(p)[:, None])
                cal_margin = fit_logistic(D_m := np.concatenate([per_fault[k]["margin"] for k in others])[:, None], y_o)(D["margin"][:, None])
                learned = fit_logistic(X_o, y_o)(X)
                const = y_o.mean()
                res.append(dict(env=env, agent=tag, fault=fname, infected_steps=len(y), change_rate=y.mean(),
                                auc_estimate=auc(p, y), auc_margin=auc(-D["margin"], y), auc_learned=auc(learned, y),
                                brier_estimate=float(np.mean((cal_est - y) ** 2)),
                                brier_margin=float(np.mean((cal_margin - y) ** 2)),
                                brier_learned=float(np.mean((learned - y) ** 2)),
                                brier_constant=float(np.mean((const - y) ** 2))))
            print(env, tag, "done", flush=True)
    r = pd.DataFrame(res); r.to_csv(os.path.join(out, "predict_masking.csv"), index=False)
    for m in ["estimate", "margin", "learned"]:
        r[f"{m}_beats_constant"] = r[f"brier_{m}"] < r.brier_constant
    r["learned_beats_margin"] = r.brier_learned < r.brier_margin
    s = r.groupby("env").agg(cells=("fault", "size"),
                             auc_estimate=("auc_estimate", "median"), auc_margin=("auc_margin", "median"),
                             auc_learned=("auc_learned", "median"),
                             estimate_beats_const=("estimate_beats_constant", "sum"),
                             margin_beats_const=("margin_beats_constant", "sum"),
                             learned_beats_const=("learned_beats_constant", "sum"),
                             learned_beats_margin=("learned_beats_margin", "sum"))
    s.to_csv(os.path.join(out, "predict_masking_summary.csv"))
    pd.set_option("display.width", 220); print(s.round(3).to_string())
    print("all cells:", len(r), "median AUC estimate/margin/learned:",
          round(r.auc_estimate.median(), 3), round(r.auc_margin.median(), 3), round(r.auc_learned.median(), 3))


if __name__ == "__main__":
    main(sys.argv[1])
