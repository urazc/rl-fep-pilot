"""
Real-bug check: the Stable-Baselines3 VecNormalize training-serving skew.

Agents are trained with observation normalisation (VecNormalize, as rl-baselines3-zoo does for Acrobot with
PPO and A2C). The Stable-Baselines3 documentation warns that at test time the saved statistics must be
loaded and the wrapper put in evaluation mode (training=False). Two common mistakes create a deployment
pipeline that differs from the training one while the weights stay the same:
  S1 statistics not loaded : a fresh VecNormalize (mean 0, var 1) that keeps updating online
  S2 left in training mode : the saved statistics are loaded but keep updating online during deployment
Correct pipeline: saved statistics, frozen (training=False).

Normalisation follows SB3: clip((obs - mean) / sqrt(var + 1e-8), -10, 10), RunningMeanStd with initial count
1e-4, updated with each observation before it is normalised. A deployment session runs 100 episodes in a
row (standard starts, then a new session for wide starts), so online statistics carry over between episodes.
For each agent, scenario and distribution: steps where the network input differs (P0), steps where the
selected action differs (P2a, shadow correct pipeline on the deployed agent's own states), episodes with a
changed decision whose faulty and correct runs both reach the 'solved' score (-100), and verdict changes.
Usage: python real_bug_vecnormalize.py OUT_DIR
"""
import sys, os, json, copy
import numpy as np, pandas as pd, torch, gymnasium as gym
from stable_baselines3 import PPO, A2C
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fep_multi as fm

torch.set_num_threads(1)
N_EP = int(os.environ.get("N_EP", 100))
JOBS = [("ppo", 1), ("ppo", 2), ("a2c", 1), ("a2c", 2)]
HP = {"ppo": dict(cls=PPO, n_envs=16, steps=1_000_000, kw=dict(n_steps=256, gae_lambda=0.94, gamma=0.99, n_epochs=4, ent_coef=0.0)),
      "a2c": dict(cls=A2C, n_envs=16, steps=500_000, kw=dict(ent_coef=0.0))}


class RMS:   # SB3 RunningMeanStd
    def __init__(self, mean, var, count): self.mean, self.var, self.count = mean.copy(), var.copy(), count
    def update(self, x):
        x = np.asarray(x, np.float64)[None]; bm, bv, bc = x.mean(0), x.var(0), 1
        d = bm - self.mean; tot = self.count + bc
        self.mean = self.mean + d * bc / tot
        m2 = self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot
        self.var = m2 / tot; self.count = tot
    def norm(self, o): return np.clip((o - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)


def train(out, algo, seed):
    d = os.path.join(out, f"Acrobot_{algo}_norm_s{seed}"); os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, "model.zip")): return d
    hp = HP[algo]
    venv = VecNormalize(make_vec_env("Acrobot-v1", n_envs=hp["n_envs"], seed=seed), norm_obs=True, norm_reward=True)
    model = hp["cls"]("MlpPolicy", venv, seed=seed, device="cpu", verbose=0, **hp["kw"])
    model.learn(total_timesteps=hp["steps"])
    model.save(os.path.join(d, "model")); venv.save(os.path.join(d, "vecnormalize.pkl"))
    return d


def episode(task, ag, init, rms_dep, rms_ref, update_dep):
    """Deployed pipeline (rms_dep, updated online if update_dep) vs shadow correct pipeline (rms_ref, frozen)."""
    o = task.reset(init); c = dict(P0=0, P2a=0, steps=0); ret = 0.0
    for t in range(task.max_t):
        if update_dep: rms_dep.update(o)
        x_dep, x_ref = rms_dep.norm(o), rms_ref.norm(o)
        q = ag.out(np.stack([x_ref, x_dep])); a_c, a_f = int(q[0].argmax()), int(q[1].argmax())
        c["P0"] += bool(np.abs(x_dep - x_ref).max() > 1e-7); c["P2a"] += a_f != a_c; c["steps"] += 1
        o, r, term = task.step(a_f); ret += r
        if term: break
    return ret, c


def main(out):
    os.makedirs(out, exist_ok=True); task = fm.AcrobotTask(); rows, gate = [], []
    for algo, seed in JOBS:
        d = train(out, algo, seed)
        ag = fm.Agent(os.path.join(d, "model.zip"), algo)
        vn = VecNormalize.load(os.path.join(d, "vecnormalize.pkl"), make_vec_env("Acrobot-v1", n_envs=1))
        saved = RMS(vn.obs_rms.mean, vn.obs_rms.var, vn.obs_rms.count)
        fresh = lambda: RMS(np.zeros(6), np.ones(6), 1e-4)
        ref = lambda: copy.deepcopy(saved)
        g = [episode(task, ag, s, ref(), ref(), False)[0] for s in task.init_states("standard", N_EP, fm.SEEDS["gate"])]
        gate.append(dict(agent=f"{algo}_s{seed}", mean_return=float(np.mean(g)), kept=bool(np.mean(g) >= task.solved)))
        print("gate", algo, seed, round(float(np.mean(g)), 1), flush=True)
        if np.mean(g) < task.solved: continue
        for scen, make_dep in [("S1 statistics not loaded", fresh), ("S2 left in training mode", ref)]:
            for dist in ["standard", "wide"]:
                inits = task.init_states(dist, N_EP, fm.SEEDS[dist])
                dep = make_dep()                       # one deployment session: statistics carry over
                for i, s in enumerate(inits):
                    r_c, _ = episode(task, ag, s, ref(), ref(), False)
                    r_f, c = episode(task, ag, s, dep, saved, True)
                    rows.append(dict(agent=f"{algo}_s{seed}", algo=algo, scenario=scen, dist=dist, ep=i, steps=c["steps"],
                                     n_P0=c["P0"], n_P2a=c["P2a"], ret_dep=r_f, ret_ref=r_c,
                                     pass_dep=r_f >= task.solved, pass_ref=r_c >= task.solved))
    pd.DataFrame(gate).to_csv(os.path.join(out, "vecnorm_gate.csv"), index=False)
    D = pd.DataFrame(rows); D.to_csv(os.path.join(out, "vecnorm_episodes.csv"), index=False)
    S = D.groupby(["scenario", "dist"]).apply(lambda g: pd.Series(dict(
        agents=g.agent.nunique(), episodes=len(g), p0_steps=g.n_P0.sum() / g.steps.sum(),
        action_change_steps=g.n_P2a.sum() / g.steps.sum(), episodes_changed=(g.n_P2a > 0).mean(),
        changed_both_pass=((g.n_P2a > 0) & g.pass_dep & g.pass_ref).mean(),
        pass_dep=g.pass_dep.mean(), pass_ref=g.pass_ref.mean(), verdict_change=(g.pass_dep != g.pass_ref).mean())),
        include_groups=False)
    S.to_csv(os.path.join(out, "vecnorm_summary.csv")); pd.set_option("display.width", 220); print(S.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
