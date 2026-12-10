"""
Why exact back-to-back replay is not enough: a benign port with quantised observations.

Deployment pipeline: the observation is quantised to 8-bit fixed point, as on embedded hardware
(256 levels over [-4 sd, +4 sd] per feature, sd from the frozen calibration). This is an intended change,
not a fault. A replay oracle that compares the deployment pipeline's network input (P0) with the
reference pipeline's on recorded fault-free trajectories flags every step on which the two differ.

For each quality-gated agent, 100 standard and 100 wide initial states, paired with the float pipeline:
  replay_flag_steps : share of steps where P0 differs (what exact replay would report)
  action_change     : share of steps where the selected action differs
  verdict_change    : share of episodes whose 'solved' verdict differs from the float pipeline
Usage: python replay_quantisation.py RESULTS_DIR
"""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fep_multi as fm


def quantiser(sigma, bits=8):
    lo, hi = -4 * sigma, 4 * sigma; step = (hi - lo) / (2 ** bits - 1)
    def q(o, p, f, s):
        return (np.round((np.clip(o, lo, hi) - lo) / step) * step + lo).astype(np.float32)
    return q


def main(out):
    rows = []
    for env in ["CartPole", "Acrobot", "LunarLander"]:
        fr = json.load(open(os.path.join(out, f"{env}_frozen.json")))
        sigma = np.array(fr["sigma"], np.float32); T = fm.TASKS[env]; task = T()
        cands = {t: (a, p) for t, a, p in fm.candidates(env, os.path.join(out, "agents"), ".")}
        q = quantiser(sigma)
        for tag in fr["agents"]:
            algo, path = cands[tag]; ag = fm.Agent(path, algo)
            for dist in ["standard", "wide"]:
                for i, s in enumerate(task.init_states(dist, fm.N_EP, fm.SEEDS[dist])):
                    c, _ = fm.episode(task, ag, s)
                    r, _ = fm.episode(task, ag, s, ofault=q, sigma=sigma)
                    rows.append(dict(env=env, agent=tag, dist=dist, ep=i, steps=r["steps"], p0=r["P0"], p2a=r["P2a"],
                                     pass_q=r["ret"] >= T.solved, pass_f=c["ret"] >= T.solved))
        print(env, "done", flush=True)
    d = pd.DataFrame(rows); d.to_csv(os.path.join(out, "replay_quantisation.csv"), index=False)
    s = d.groupby("env").apply(lambda g: pd.Series(dict(
        episodes=len(g), replay_flag_steps=g.p0.sum() / g.steps.sum(), replay_flag_episodes=(g.p0 > 0).mean(),
        action_change_steps=g.p2a.sum() / g.steps.sum(), verdict_change=(g.pass_q != g.pass_f).mean())),
        include_groups=False)
    s.to_csv(os.path.join(out, "replay_quantisation_summary.csv")); print(s.round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
