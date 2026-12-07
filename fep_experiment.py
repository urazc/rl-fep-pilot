"""
Controlled FEP pilot on CartPole-v1.

One trained DQN agent (frozen weights) is executed through two observation pipelines:
  - correct pipeline:  network input = environment observation
  - faulty pipeline:   network input = fault(observation)      (the system under test, SUT)
Both pipelines share the same weights, so any internal difference is caused by the fault,
not by training variation.

Labels are produced per (fault, test distribution, episode, step, observation point):
  P0  infection at the fault site      : processed input differs from the correct one
  P1  infection inside the network     : Q-vector differs
  P2  propagation to the chosen action : argmax differs
  P3  propagation to the return        : episode return differs from the correct run
  P4  propagation to a safety property : "cart stays within |x| <= 1.0" verdict differs
Ground truth uses a shadow correct pipeline evaluated on the SUT's own states.

Observable signals (what a test tool could compute WITHOUT knowing the fault or the correct output)
are taken from the SUT only: its Q-margin and a first-order distance to the decision boundary.

Fault-free replicas (independently trained, different seeds) are used to measure how often a
naive differential test ("SUT action != replica action") raises alarms with no fault present.

Usage: python fep_experiment.py   (expects dqn_seed0.zip and best_seed*/best_model.zip from train.py / train_best.py)
"""
import glob, json, os
import numpy as np, gymnasium as gym, torch, pandas as pd
from scipy.stats import rankdata
from stable_baselines3 import DQN

torch.set_num_threads(2)
N_EP = int(__import__("os").environ.get("N_EP", 100))            # episodes per test distribution
MAX_T = 500
X_LIMIT = 1.6         # safety property: |cart position| <= 1.6 for the whole episode
TOL = 1e-7

REF_PATH = os.path.normpath("best_seed4/best_model.zip")   # safest fault-free agent (chosen before fault injection)
# normpath: paths are compared the same way on Windows ("\\") and Linux ("/")
REF = DQN.load(REF_PATH, device="cpu")
QNET = REF.q_net.eval()


def qvals(x):
    with torch.no_grad():
        return QNET(torch.as_tensor(np.atleast_2d(x), dtype=torch.float32)).numpy()


# ---------------------------------------------------------------- faults
# Each fault maps (current observation, previous observation) -> processed observation.
# obs = [cart position x, cart velocity, pole angle theta, pole angular velocity]
def f1(o, p): return o * np.array([1, 1, -1, 1], np.float32)                       # angle sign flipped
def f2(o, p): return f1(o, p) if abs(o[2]) < 0.02 else o.copy()                     # flipped only near upright
def f3(o, p): return o + np.array([0.3, 0, 0, 0], np.float32)                       # position offset
def f4(o, p): return o * np.array([1, 1, 1, 0.7], np.float32)                       # angular velocity scaled
def f5(o, p): return np.array([o[0], p[1], o[2], o[3]], np.float32)                 # stale cart velocity
def f6(o, p): return np.array([np.clip(o[0], -0.3, 0.3), o[1], o[2], o[3]], np.float32)  # position clipped

FAULTS = {
    "F1 angle sign": (f1, 2), "F2 angle sign if |theta|<0.02": (f2, 2),
    "F3 position +0.3": (f3, 0), "F4 ang. velocity x0.7": (f4, 3),
    "F5 stale cart velocity": (f5, 1), "F6 position clipped to 0.3": (f6, 0),
}

# ---------------------------------------------------------------- test distributions
def init_states(kind, n, seed):
    rng = np.random.default_rng(seed)
    if kind == "standard":   # CartPole's own reset distribution: each variable ~ U(-0.05, 0.05)
        return rng.uniform(-0.05, 0.05, size=(n, 4)).astype(np.float32)
    # "wide": plausible but harder starts, still inside CartPole's valid region
    lo = np.array([-1.5, -0.5, -0.10, -0.5]); hi = -lo
    return rng.uniform(lo, hi, size=(n, 4)).astype(np.float32)

DISTS = {"standard": init_states("standard", N_EP, 1), "wide": init_states("wide", N_EP, 2)}


def run(init, fault=None, policy_net=None):
    """Run one episode with the SUT (faulty pipeline if fault given). A shadow correct pipeline
    is evaluated on every visited state to produce ground-truth labels."""
    env = gym.make("CartPole-v1").unwrapped
    env.reset(seed=0)
    env.state = init.astype(np.float64).copy()
    o = init.copy(); prev = o.copy()
    rows, ret, maxx = [], 0.0, abs(float(o[0]))
    for t in range(MAX_T):
        xin_c = o
        xin_f = fault(o, prev) if fault else o
        q = qvals(np.stack([xin_c, xin_f])) if policy_net is None else None
        if policy_net is not None:          # a fault-free replica as the SUT
            with torch.no_grad():
                qf = policy_net(torch.as_tensor(o[None], dtype=torch.float32)).numpy()[0]
            qc = qvals(o)[0]; q = np.stack([qc, qf])
        a_c, a_f = int(q[0].argmax()), int(q[1].argmax())
        rows.append(dict(t=t, obs=o.copy(), xin_f=xin_f.copy(),
                         inf_P0=bool(np.abs(xin_f - xin_c).max() > TOL),
                         inf_P1=bool(np.abs(q[1] - q[0]).max() > 1e-6),
                         prop_P2=a_f != a_c, a_c=a_c, a_f=a_f,
                         margin_sut=float(abs(q[1][1] - q[1][0]))))
        prev = o
        o, r, term, trunc, _ = env.step(a_f)
        o = np.asarray(o, np.float32); ret += r; maxx = max(maxx, abs(float(o[0])))
        if term:
            break
    return rows, ret, maxx <= X_LIMIT


def boundary_distance(xin):
    """Observable: first-order distance (in network-input space) to the SUT's decision boundary,
    overall and along each input feature. Needs only the SUT's network, not the fault."""
    x = torch.tensor(xin, dtype=torch.float32, requires_grad=True)
    q = QNET(x); m = q[:, 1] - q[:, 0]
    g, = torch.autograd.grad(m.sum(), x)
    m, g = m.detach().numpy(), g.numpy()
    d_all = np.abs(m) / (np.linalg.norm(g, axis=1) + 1e-12)
    d_feat = np.abs(m)[:, None] / (np.abs(g) + 1e-12)
    return d_all, d_feat, m, g


def auc(score, label):
    label = np.asarray(label, bool)
    if label.all() or (~label).all():
        return float("nan")
    r = rankdata(score)
    n1 = label.sum(); n0 = (~label).sum()
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---------------------------------------------------------------- 1. reference (correct) runs
ref = {k: [run(s) for s in v] for k, v in DISTS.items()}

ep_rows, step_frames, pred_rows = [], [], []
for dname, inits in DISTS.items():
    ref_ret = np.array([r[1] for r in ref[dname]]); ref_ok = np.array([r[2] for r in ref[dname]])
    ep_rows.append(dict(fault="none (correct)", dist=dname, mean_return=ref_ret.mean(),
                        success=(ref_ret >= MAX_T).mean(), property_ok=ref_ok.mean()))
    for fname, (fault, feat) in FAULTS.items():
        res = [run(s, fault) for s in inits]
        rets = np.array([r[1] for r in res]); oks = np.array([r[2] for r in res])
        steps = pd.DataFrame([dict(fault=fname, dist=dname, ep=i, **{k: v for k, v in row.items() if k not in ("obs", "xin_f")})
                              for i, (rows, _, _) in enumerate(res) for row in rows])
        xin = np.stack([row["xin_f"] for rows, _, _ in res for row in rows])
        xc = np.stack([row["obs"] for rows, _, _ in res for row in rows])
        d_all, d_feat, m, g = boundary_distance(xin)
        steps["d_all"] = d_all; steps["d_fault_feature"] = d_feat[:, feat]
        # first-order mechanism check (uses ground truth delta): action flips iff m + g.(x_c - x_f) changes sign
        delta = xc - xin
        steps["first_order_flip"] = np.sign(m) != np.sign(m + (g * delta).sum(1))
        step_frames.append(steps)

        inf_ep = steps.groupby("ep").inf_P0.any().reindex(range(N_EP), fill_value=False).values
        act_ep = steps.groupby("ep").prop_P2.any().reindex(range(N_EP), fill_value=False).values
        ep_rows.append(dict(
            fault=fname, dist=dname, mean_return=rets.mean(), success=(rets >= MAX_T).mean(),
            property_ok=oks.mean(),
            ep_infected=inf_ep.mean(),
            ep_infected_action_masked=(inf_ep & ~act_ep).mean(),
            ep_infected_return_masked=(inf_ep & (rets == ref_ret)).mean(),
            ep_infected_property_masked=(inf_ep & (oks == ref_ok)).mean(),
            ep_action_diff_but_return_same=(act_ep & (rets == ref_ret)).mean(),
        ))
        inf = steps[steps.inf_P0]
        if len(inf):
            pred_rows.append(dict(
                fault=fname, dist=dname, infected_steps=len(inf),
                step_infection_rate=steps.inf_P0.mean(),
                P_mask_action_given_infected=1 - inf.prop_P2.mean(),
                P_mask_Q_given_infected=1 - inf.inf_P1.mean(),
                AUC_margin=auc(-inf.margin_sut.values, inf.prop_P2.values),
                AUC_boundary_dist=auc(-inf.d_all.values, inf.prop_P2.values),
                AUC_dist_along_fault_feature=auc(-inf.d_fault_feature.values, inf.prop_P2.values),
                first_order_agreement=(inf.first_order_flip == inf.prop_P2).mean(),
            ))

# ---------------------------------------------------------------- 2. fault-free replicas: false alarms
rep_rows = []
for path in ["dqn_seed0.zip"] + [p for p in sorted(glob.glob(os.path.join("best_seed*", "best_model.zip"))) if os.path.normpath(p) != REF_PATH]:
    rep = DQN.load(path, device="cpu"); rnet = rep.q_net.eval()
    for dname, inits in DISTS.items():
        # replica as SUT on its own trajectory; reference evaluated in shadow -> naive differential alarms
        res = [run(s, policy_net=rnet) for s in inits]
        rets = np.array([r[1] for r in res]); oks = np.array([r[2] for r in res])
        diff = np.array([row["prop_P2"] for rows, _, _ in res for row in rows])
        rep_rows.append(dict(replica=os.path.normpath(path).split(os.sep)[0].replace(".zip", ""), dist=dname, mean_return=rets.mean(),
                             success=(rets >= MAX_T).mean(), property_ok=oks.mean(),
                             step_action_disagreement=diff.mean(),
                             episodes_with_disagreement=np.mean([any(r["prop_P2"] for r in rows) for rows, _, _ in res])))

ep = pd.DataFrame(ep_rows); pr = pd.DataFrame(pred_rows); rp = pd.DataFrame(rep_rows)
ep.to_csv("results_episodes.csv", index=False); pr.to_csv("results_steps.csv", index=False)
rp.to_csv("results_replicas.csv", index=False)
pd.concat(step_frames).to_csv("labels_per_step.csv.gz", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(ep.round(3).to_string(index=False)); print(); print(pr.round(3).to_string(index=False)); print(); print(rp.round(3).to_string(index=False))
