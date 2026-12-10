"""
Real-bug replay: Stable-Baselines3 issue #181, evaluation on the preprocessed reward.

Before SB3 1.0 (March 2021), evaluate_policy summed the reward returned by the wrapped environment. Since 1.0
it uses the reward recorded by a Monitor wrapper if one is present; without a Monitor (or with the Monitor
placed above a reward-changing wrapper) it still sums the wrapped reward, as its documentation now says.
With a saved VecNormalize(norm_reward=True), the wrapped reward is r / sqrt(ret_rms.var + 1e-8), clipped to
[-10, 10]; this scaling applies even when the wrapper is frozen (training=False).

The bug sits in the oracle, not in the agent: the agent acts exactly as before, but the 'solved' verdict
(episode return >= -100 for Acrobot) is computed on the scaled reward. We replay it on the four frozen Acrobot
agents (PPO, A2C; trained with VecNormalize) from real_bug_vecnormalize.py, under the fault-free pipeline,
the VecNormalize skew S1 (statistics not loaded), and the pilot's observation (O1-O6) and action (A1-A3)
faults. For each episode: the true return, the return evaluate_policy would report under the bug, and the
two verdicts. Paired initial states: 100 standard, 100 wide (same seeds as the pilot).

A check with the real SB3 evaluate_policy (DummyVecEnv without Monitor vs make_vec_env with Monitor) confirms
that the scaled return replicated here matches what SB3 reports.
Usage: python real_bug_eval_reward.py VECNORM_DIR OUT_DIR
"""
import sys, os, copy, warnings
import numpy as np, pandas as pd, torch, gymnasium as gym
from stable_baselines3 import PPO, A2C
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from stable_baselines3.common.evaluation import evaluate_policy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fep_multi as fm
from real_bug_vecnormalize import RMS, JOBS

torch.set_num_threads(1)
N_EP = int(os.environ.get("N_EP", 100))


def episode(task, ag, init, rms_ref, rms_dep=None, ofault=None, afault=None, ret_scale=1.0, sigma=None):
    """Faulty pipeline acts; shadow correct pipeline (rms_ref, frozen) on the same states.
    rms_dep: deployed observation statistics, updated online (S1); None = the saved frozen ones."""
    o = task.reset(init); prev = o.copy(); first = o.copy(); prev_chosen = 0; prev_applied = 0
    ret = ret_bug = 0.0; n_act = n_p2b = 0
    for t in range(task.max_t):
        xin = ofault(o, prev, first, sigma) if ofault else o
        if rms_dep is not None: rms_dep.update(xin)
        x_ref = rms_ref.norm(o); x_dep = (rms_dep or rms_ref).norm(xin)
        q = ag.out(np.stack([x_ref, x_dep])); a_c, a_f = int(q[0].argmax()), int(q[1].argmax())
        if afault is None: applied = a_f
        elif afault == "delay": applied = a_f if t == 0 else prev_chosen
        else: applied = afault(a_f, prev_applied, t)
        prev_chosen = a_f; n_p2b += applied != a_c; n_act += 1
        prev = o; prev_applied = applied
        o, r, term = task.step(applied)
        ret += r; ret_bug += float(np.clip(r / ret_scale, -10, 10))
        if term: break
    return ret, ret_bug, n_p2b, n_act


def sb3_check(d, algo, n=20):
    """Real SB3 evaluate_policy: without Monitor (bug path) and with Monitor (fixed path)."""
    cls = PPO if algo == "ppo" else A2C
    out = {}
    for name, venv in [("no_monitor", DummyVecEnv([lambda: gym.make("Acrobot-v1")])),
                       ("monitor", make_vec_env("Acrobot-v1", n_envs=1))]:
        vn = VecNormalize.load(os.path.join(d, "vecnormalize.pkl"), venv); vn.training = False
        venv.seed(123)
        model = cls.load(os.path.join(d, "model.zip"), device="cpu")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r, l = evaluate_policy(model, vn, n_eval_episodes=n, deterministic=True, return_episode_rewards=True)
        out[name] = (np.asarray(r, float), np.asarray(l, int))
    return out


def main(vdir, out):
    os.makedirs(out, exist_ok=True); task = fm.AcrobotTask(); rows, chk = [], []
    ofs = fm.obs_faults("Acrobot"); afs = fm.act_faults("Acrobot", 3)
    for algo, seed in JOBS:
        d = os.path.join(vdir, f"Acrobot_{algo}_norm_s{seed}"); agent = f"{algo}_s{seed}"
        ag = fm.Agent(os.path.join(d, "model.zip"), algo)
        vn = VecNormalize.load(os.path.join(d, "vecnormalize.pkl"), make_vec_env("Acrobot-v1", n_envs=1))
        saved = RMS(vn.obs_rms.mean, vn.obs_rms.var, vn.obs_rms.count)
        scale = float(np.sqrt(vn.ret_rms.var + vn.epsilon)); assert vn.norm_reward
        sigma = np.sqrt(saved.var)        # O2 offset: 0.3 sd of each feature, from the saved statistics
        # SB3 check: scaled return from real evaluate_policy vs length-based replica (-1 per step, last step 0)
        c = sb3_check(d, algo)
        r_nm, l_nm = c["no_monitor"]; r_m, l_m = c["monitor"]
        rep = np.array([-(L - 1) / scale if L < 500 else -L / scale for L in l_nm])
        chk.append(dict(agent=agent, ret_scale=scale, sb3_no_monitor_mean=r_nm.mean(), replica_mean=rep.mean(),
                        max_abs_diff=float(np.abs(rep - r_nm).max()), sb3_monitor_mean=r_m.mean(),
                        mean_len=l_nm.mean()))
        print(chk[-1], flush=True)
        faults = [("fault-free", {}), ("S1 statistics not loaded", dict(dep=True))]
        faults += [(k, dict(o=f)) for k, f in ofs.items()] + [(k, dict(a=f)) for k, f in afs.items()]
        for fname, f in faults:
            for dist in ["standard", "wide"]:
                inits = task.init_states(dist, N_EP, fm.SEEDS[dist])
                dep = RMS(np.zeros(6), np.ones(6), 1e-4) if f.get("dep") else None   # one session
                for i, s in enumerate(inits):
                    r0, _, _, _ = episode(task, ag, s, copy.deepcopy(saved), ret_scale=scale)
                    r, rb, p2b, n = episode(task, ag, s, copy.deepcopy(saved), rms_dep=dep, ofault=f.get("o"),
                                            afault=f.get("a"), ret_scale=scale, sigma=sigma)
                    rows.append(dict(agent=agent, fault=fname, dist=dist, ep=i, steps=n, n_P2b=p2b,
                                     ret_ref=r0, ret=r, ret_reported=rb, pass_ref=r0 >= task.solved,
                                     pass_true=r >= task.solved, pass_reported=rb >= task.solved))
            print(agent, fname, flush=True)
    pd.DataFrame(chk).to_csv(os.path.join(out, "evalrew_sb3_check.csv"), index=False)
    D = pd.DataFrame(rows); D.to_csv(os.path.join(out, "evalrew_episodes.csv"), index=False)
    # Episode level, by fault family
    D["family"] = D.fault.str.slice(0, 1).map({"f": "fault-free", "S": "S1", "O": "observation", "A": "action"})
    E = D.groupby(["family", "dist"]).apply(lambda g: pd.Series(dict(
        episodes=len(g), pass_true=g.pass_true.mean(), pass_reported=g.pass_reported.mean(),
        fail_true=(~g.pass_true).sum(), fail_hidden=((~g.pass_true) & g.pass_reported).sum(),
        min_reported=g.ret_reported.min(), max_true_fail=g.ret[~g.pass_true].min() if (~g.pass_true).any() else np.nan)),
        include_groups=False)
    E.to_csv(os.path.join(out, "evalrew_episode_summary.csv"))
    # Agent-fault level: the developer's check is the mean return over the evaluation episodes
    P = D.groupby(["agent", "fault", "dist"]).agg(mean_true=("ret", "mean"), mean_reported=("ret_reported", "mean"),
                                                   changed=("n_P2b", lambda x: (x > 0).mean())).reset_index()
    P["fails_true"] = P.mean_true < task.solved; P["fails_reported"] = P.mean_reported < task.solved
    P.to_csv(os.path.join(out, "evalrew_agent_fault.csv"), index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(chk).round(3).to_string()); print(E.round(3).to_string())
    print("agent-fault-dist cells:", len(P), "| fail on true mean:", int(P.fails_true.sum()),
          "| of these flagged by reported mean:", int((P.fails_true & P.fails_reported).sum()))
    print(P[P.fails_true].round(1).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
