"""
A return-free oracle: the fresh-pipeline metamorphic relation (MR).

Relation: for a pipeline that is meant to be memoryless (no frame stacking or delay by design, as in all
three environments here), the action applied at a step must equal the action that a freshly started
pipeline would apply to the same raw observation. The oracle needs only the system under test: it starts a
second copy of the pipeline on the current observation and compares the two actions. It never looks at
rewards or returns.

Validity check: every quality-gated agent runs its correct pipeline on 100 standard and 100 wide starts;
the relation must hold at every step.
Detection: every agent x observation/action fault x distribution x 100 episodes (same initial states and
deterministic trajectories as fep_multi.py). An episode is flagged if the relation fails at any step.
Flags are joined with RESULTS_DIR/<env>_episodes.csv to report how many episodes that the return-threshold
test passed (decisions changed, faulty and correct run both 'solved') the relation flags.
Usage: python mr_oracle.py RESULTS_DIR
"""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fep_multi as fm


def episode_mr(task, ag, init, ofault=None, afault=None, sigma=None):
    o = task.reset(init); prev = o.copy(); first = o.copy(); prev_chosen = 0; viol = 0; steps = 0
    for t in range(task.max_t):
        xin = ofault(o, prev, first, sigma) if ofault else o
        a_f = int(ag.out(np.stack([o, xin]))[1].argmax())   # same 2-row batch as fep_multi.py (identical floats)
        if afault is None: applied = a_f
        elif afault == "delay": applied = a_f if t == 0 else prev_chosen
        else: applied = afault(a_f, 0, t)
        # fresh pipeline on the same raw observation: no history (prev = first = current observation)
        xin_fresh = ofault(o, o, o, sigma) if ofault else o
        a_fresh = int(ag.out(np.stack([o, xin_fresh]))[1].argmax())
        applied_fresh = a_fresh if afault in (None, "delay") else afault(a_fresh, 0, 0)
        viol += applied != applied_fresh; steps += 1
        prev_chosen = a_f; prev = o
        o, r, term = task.step(applied)
        if term: break
    return viol, steps


def main(out):
    val, det = [], []
    for env in ["CartPole", "Acrobot", "LunarLander"]:
        fr = json.load(open(os.path.join(out, f"{env}_frozen.json")))
        sigma = np.array(fr["sigma"], np.float32)
        T = fm.TASKS[env]; task = T()
        cands = {t: (a, p) for t, a, p in fm.candidates(env, os.path.join(out, "agents"), ".")}
        n_act = {"CartPole": 2, "Acrobot": 3, "LunarLander": 4}[env]
        OF, AF = fm.obs_faults(env), fm.act_faults(env, n_act)
        for tag in fr["agents"]:
            algo, path = cands[tag]; ag = fm.Agent(path, algo)
            for dist in ["standard", "wide"]:
                inits = task.init_states(dist, fm.N_EP, fm.SEEDS[dist])
                for i, s in enumerate(inits):
                    v, n = episode_mr(task, ag, s); val.append(dict(env=env, agent=tag, dist=dist, ep=i, violations=v, steps=n))
                for fname, f in list(OF.items()) + list(AF.items()):
                    kw = dict(ofault=f) if fname.startswith("O") else dict(afault=f)
                    for i, s in enumerate(inits):
                        v, n = episode_mr(task, ag, s, sigma=sigma, **kw)
                        det.append(dict(env=env, agent=tag, fault=fname, dist=dist, ep=i, mr_violations=v, mr_steps=n))
            print(env, tag, "done", flush=True)
    V = pd.DataFrame(val); D = pd.DataFrame(det)
    V.to_csv(os.path.join(out, "mr_validation.csv"), index=False); D.to_csv(os.path.join(out, "mr_detection.csv"), index=False)
    E = pd.concat([pd.read_csv(os.path.join(out, f"{e}_episodes.csv")) for e in ["CartPole", "Acrobot", "LunarLander"]])
    M = E.merge(D, on=["env", "agent", "fault", "dist", "ep"])
    assert (M.steps == M.mr_steps).all(), "trajectories differ from fep_multi.py"
    M["flag"] = M.mr_violations > 0
    M["masked_by_return"] = (M.n_P2b > 0) & M.pass_sut & M.pass_ref
    rows = []
    for (env, fault), g in M.groupby(["env", "fault"], sort=False):
        mb = g[g.masked_by_return]
        rows.append(dict(env=env, fault=fault, episodes=len(g), flagged=g.flag.mean(),
                         masked_by_return=len(mb), masked_flagged=mb.flag.mean() if len(mb) else np.nan))
    S = pd.DataFrame(rows); S.to_csv(os.path.join(out, "mr_summary.csv"), index=False)
    print("validation: episodes", len(V), "steps", int(V.steps.sum()), "violations", int(V.violations.sum()))
    pd.set_option("display.width", 200); print(S.round(3).to_string(index=False))
    for env in ["CartPole", "Acrobot", "LunarLander"]:
        g = M[(M.env == env) & M.masked_by_return]
        print(env, "episodes masked by the return check:", len(g), "flagged by the MR:", int(g.flag.sum()))


if __name__ == "__main__":
    main(sys.argv[1])
