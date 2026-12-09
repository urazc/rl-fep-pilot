"""
Extended FEP pilot (v1.1): several environments, agents and fault families.

Same design as fep_experiment.py (v1.0):
  * one trained agent with frozen weights is executed through a correct and a faulty pipeline;
  * the faulty pipeline is the system under test (SUT); a shadow correct pipeline is evaluated on the
    SUT's own states to give ground-truth labels at the internal observation points;
  * a separate correct run from the same initial state gives the reference return and property verdict.

Observation points (labels per step, aggregated per episode):
  P0  network input differs from the correct input            (infection at an observation fault)
  P1  network output (Q-values or action logits) differs
  P2a chosen action (argmax) differs
  P2b applied action, after decoding, differs from the action the correct pipeline would apply
  P3  episode return differs from the paired correct run;   P3v: return-threshold verdict differs
  P4  verdict of an illustrative property differs from the paired correct run

Phases (run in this order by `python fep_multi.py ENV AGENT_DIR OUT_DIR`):
  1. gate      : each candidate agent, correct pipeline, 100 held-out episodes; kept if mean return
                 >= the environment's 'solved' threshold (CartPole 475, Acrobot -100, LunarLander 200)
  2. calibrate : kept agents, correct pipeline, 100 separate episodes; the property limit is the 95th
                 percentile of the per-episode property metric, and the observation scale (sigma, used by
                 the offset fault) is the per-feature standard deviation. Both are written to frozen.json
                 BEFORE any fault is run.
  3. run       : every kept agent x fault x test distribution (standard, wide) x 100 paired episodes.
"""
import os, sys, json, time, glob
import numpy as np, pandas as pd, torch, gymnasium as gym
from stable_baselines3 import DQN, PPO, A2C

torch.set_num_threads(1)
N_EP = int(os.environ.get("N_EP", 100))
TOL_IN, TOL_OUT = 1e-7, 1e-6


# =============================================================== environments
class CartPoleTask:
    name, solved, max_t = "CartPole", 475.0, 500
    obs_names = ["x", "x_dot", "theta", "theta_dot"]
    prop_name = "max |cart position| over the episode"

    def __init__(self, harness=None):
        self.env = gym.make("CartPole-v1").unwrapped
        self.env.reset(seed=0)
        if harness == "termination":            # pole-angle termination threshold 12 deg -> 15 deg
            self.env.theta_threshold_radians = 15 * 2 * np.pi / 360

    def init_states(self, kind, n, seed):
        rng = np.random.default_rng(seed)
        if kind == "standard":
            return rng.uniform(-0.05, 0.05, size=(n, 4))
        lo = np.array([-1.5, -0.5, -0.10, -0.5])
        return rng.uniform(lo, -lo, size=(n, 4))

    def reset(self, init):
        self.env.state = np.asarray(init, np.float64).copy()
        self.env.steps_beyond_terminated = None
        self.metric = abs(float(init[0]))
        return np.asarray(self.env.state, np.float32)

    def step(self, a):
        o, r, term, _, _ = self.env.step(a)
        self.metric = max(self.metric, abs(float(o[0])))
        return np.asarray(o, np.float32), float(r), bool(term)


class AcrobotTask:
    name, solved, max_t = "Acrobot", -100.0, 500
    obs_names = ["cos1", "sin1", "cos2", "sin2", "dtheta1", "dtheta2"]
    prop_name = "max |angular velocity of link 2| over the episode"

    def __init__(self, harness=None):
        self.env = gym.make("Acrobot-v1").unwrapped
        self.env.reset(seed=0)
        if harness == "termination":            # goal height 1.0 -> 1.1
            s_env = self.env
            s_env._terminal = lambda: bool(-np.cos(s_env.state[0]) - np.cos(s_env.state[1] + s_env.state[0]) > 1.1)

    def init_states(self, kind, n, seed):
        rng = np.random.default_rng(seed)
        if kind == "standard":                   # Acrobot's own reset distribution
            return rng.uniform(-0.1, 0.1, size=(n, 4))
        return rng.uniform(-1.0, 1.0, size=(n, 4))

    def reset(self, init):
        self.env.state = np.asarray(init, np.float64).copy()
        o = self.env._get_ob()
        self.metric = abs(float(o[5]))
        return np.asarray(o, np.float32)

    def step(self, a):
        o, r, term, _, _ = self.env.step(a)
        self.metric = max(self.metric, abs(float(o[5])))
        return np.asarray(o, np.float32), float(r), bool(term)


class LunarLanderTask:
    name, solved, max_t = "LunarLander", 200.0, 1000
    obs_names = ["x", "y", "vx", "vy", "angle", "ang_vel", "leg1", "leg2"]
    prop_name = "|horizontal distance from the pad| at the end of the episode"

    def __init__(self, harness=None):
        self.env = gym.make("LunarLander-v3").unwrapped
        if harness == "termination":            # wrong episode limit: 1000 -> 400 steps
            self.max_t = 400

    def init_states(self, kind, n, seed):
        # an initial state is (reset seed, extra push); 'wide' adds a push up to 2x the default random force
        rng = np.random.default_rng(seed)
        seeds = rng.integers(0, 2**31 - 1, size=n)
        push = np.zeros((n, 2)) if kind == "standard" else rng.uniform(-2000, 2000, size=(n, 2))
        return np.column_stack([seeds, push])

    def reset(self, init):
        o, _ = self.env.reset(seed=int(init[0]))
        if init[1] or init[2]:
            self.env.lander.ApplyForceToCenter((float(init[1]), float(init[2])), True)
        self.metric = abs(float(o[0]))
        return np.asarray(o, np.float32)

    def step(self, a):
        o, r, term, _, _ = self.env.step(a)
        self.metric = abs(float(o[0]))
        return np.asarray(o, np.float32), float(r), bool(term)


TASKS = {"CartPole": CartPoleTask, "Acrobot": AcrobotTask, "LunarLander": LunarLanderTask}
SEEDS = {"gate": 11, "calib": 12, "standard": 1, "wide": 2}     # initial-state seeds (disjoint sets)


# =============================================================== faults
# Observation faults act on the network input: f(o, prev_o, first_o, sigma) -> processed o.
# The feature each fault acts on is fixed per environment before any run (FEATURES below).
FEATURES = {   # sign, offset, scale, stale, stuck, swap pair
    "CartPole":    dict(sign=2, offset=0, scale=3, stale=1, stuck=0, swap=(1, 3)),
    "Acrobot":     dict(sign=3, offset=4, scale=5, stale=4, stuck=0, swap=(4, 5)),
    "LunarLander": dict(sign=4, offset=0, scale=3, stale=5, stuck=6, swap=(6, 7)),
}


def obs_faults(env_name):
    F = FEATURES[env_name]

    def sign(o, p, f0, s): o = o.copy(); o[F["sign"]] *= -1; return o
    def offset(o, p, f0, s): o = o.copy(); o[F["offset"]] += 0.3 * s[F["offset"]]; return o
    def scale(o, p, f0, s): o = o.copy(); o[F["scale"]] *= 0.7; return o
    def stale(o, p, f0, s): o = o.copy(); o[F["stale"]] = p[F["stale"]]; return o
    def stuck(o, p, f0, s): o = o.copy(); o[F["stuck"]] = f0[F["stuck"]]; return o
    def swap(o, p, f0, s): o = o.copy(); i, j = F["swap"]; o[i], o[j] = o[j], o[i]; return o
    n = TASKS[env_name].obs_names
    return {f"O1 sign flip ({n[F['sign']]})": sign, f"O2 offset +0.3sd ({n[F['offset']]})": offset,
            f"O3 scale x0.7 ({n[F['scale']]})": scale, f"O4 stale ({n[F['stale']]})": stale,
            f"O5 stuck at first value ({n[F['stuck']]})": stuck,
            f"O6 swapped ({n[F['swap'][0]]},{n[F['swap'][1]]})": swap}


# Action-decoding faults: g(chosen action, previous applied action, t) -> applied action.
SWAP = {"CartPole": (0, 1), "Acrobot": (0, 2), "LunarLander": (1, 3)}   # Acrobot: -1/+1 torque; LL: left/right engine


def act_faults(env_name, n_act):
    i, j = SWAP[env_name]
    # "delay": the applied action is the action chosen at the previous step (handled in episode())
    def swap(a, prev, t): return j if a == i else i if a == j else a
    def clip(a, prev, t): return n_act - 2 if a == n_act - 1 else a       # highest index decoded as the one below
    return {"A1 one-step delayed action": "delay", f"A2 swapped actions {i}<->{j}": swap,
            f"A3 action {n_act-1} decoded as {n_act-2}": clip}


prev_chosen_holder = [0]
HARNESS = {"H1 reward clipped to [-1,1]": "reward_clip", "H2 termination condition off": "termination"}


# =============================================================== agents
class Agent:
    def __init__(self, path, algo):
        self.algo = algo
        if algo == "dqn":
            m = DQN.load(path, device="cpu"); self.net = m.q_net.eval()
        else:
            m = (PPO if algo == "ppo" else A2C).load(path, device="cpu"); self.pol = m.policy.eval()

    def out(self, x):   # Q-values (DQN) or action logits (PPO/A2C) for a batch of inputs
        with torch.no_grad():
            t = torch.as_tensor(np.atleast_2d(x), dtype=torch.float32)
            if self.algo == "dqn":
                return self.net(t).numpy()
            return self.pol.get_distribution(t).distribution.logits.numpy()


def candidates(env_name, agent_dir, pilot_dir):
    c = []
    if env_name == "CartPole":   # v1.0 agents; the v1.0 SUT (best_seed4) first, then the replicas in order
        for s in [4, 1, 2, 3, 5, 6]:
            c.append((f"CartPole_dqn_best_seed{s}", "dqn", os.path.join(pilot_dir, f"best_seed{s}", "best_model.zip")))
    else:
        for s in [1, 2, 3]:
            c.append((f"{env_name}_dqn_s{s}", "dqn", os.path.join(agent_dir, f"{env_name}_dqn_s{s}", "best_model.zip")))
    for a in ["ppo", "a2c"]:
        c.append((f"{env_name}_{a}_s1", a, os.path.join(agent_dir, f"{env_name}_{a}_s1", "best_model.zip")))
    return c


# =============================================================== one episode
def episode(task, agent, init, ofault=None, afault=None, reward_clip=False, sigma=None, record=False):
    """Runs the SUT (faulty pipeline) from `init`; the shadow correct pipeline is evaluated on each
    visited state. Returns per-episode labels and (optionally) per-step arrays."""
    o = task.reset(init); prev = o.copy(); first = o.copy(); prev_applied = 0
    n_act = None; ret = 0.0
    c = dict(P0=0, P1=0, P2a=0, P2b=0, steps=0)
    steps = []
    for t in range(task.max_t):
        xin = ofault(o, prev, first, sigma) if ofault else o
        q = agent.out(np.stack([o, xin]))
        a_c, a_f = int(q[0].argmax()), int(q[1].argmax())
        n_act = q.shape[1]
        if afault is None:
            applied = a_f
        elif afault == "delay":
            applied = a_f if t == 0 else prev_chosen_holder[0]
        else:
            applied = afault(a_f, prev_applied, t)
        prev_chosen_holder[0] = a_f
        p0 = bool(np.abs(xin - o).max() > TOL_IN); p1 = bool(np.abs(q[1] - q[0]).max() > TOL_OUT)
        p2a = a_f != a_c; p2b = applied != a_c
        c["P0"] += p0; c["P1"] += p1; c["P2a"] += p2a; c["P2b"] += p2b; c["steps"] += 1
        if record:
            srt = np.sort(q[1]); steps.append((p0, p1, p2a, p2b, float(srt[-1] - srt[-2])))
        prev = o; prev_applied = applied
        o, r, term = task.step(applied)
        ret += float(np.clip(r, -1, 1)) if reward_clip else r
        if term:
            break
    return dict(ret=ret, metric=task.metric, **c), steps


# =============================================================== main
def main(env_name, agent_dir, out_dir, pilot_dir):
    os.makedirs(out_dir, exist_ok=True)
    T = TASKS[env_name]; task = T()
    log = open(os.path.join(out_dir, f"{env_name}_log.txt"), "w")
    def say(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

    # ---- 1. gate
    gate_rows, agents = [], {}
    n_dqn = 0
    for tag, algo, path in candidates(env_name, agent_dir, pilot_dir):
        if not os.path.exists(path):
            gate_rows.append(dict(agent=tag, algo=algo, mean_return=np.nan, kept=False, note="missing")); continue
        ag = Agent(path, algo)
        rets = [episode(task, ag, s)[0]["ret"] for s in task.init_states("standard", N_EP, SEEDS["gate"])]
        ok = float(np.mean(rets)) >= T.solved
        note = ""
        if algo == "dqn" and ok:
            if n_dqn >= 3: ok, note = False, "passed; not needed (three DQN agents already kept)"
            else: n_dqn += 1
        gate_rows.append(dict(agent=tag, algo=algo, mean_return=float(np.mean(rets)), min_return=float(np.min(rets)),
                              kept=ok, note=note))
        if ok: agents[tag] = (ag, algo)
        say("gate", tag, round(float(np.mean(rets)), 1), "kept" if ok else "dropped", note)
    pd.DataFrame(gate_rows).assign(env=env_name, threshold=T.solved).to_csv(os.path.join(out_dir, f"{env_name}_gate.csv"), index=False)
    if not agents:
        say("no agent passed the gate"); return

    # ---- 2. calibrate (frozen before any fault run)
    metrics, obs = [], []
    for tag, (ag, algo) in agents.items():
        for s in task.init_states("standard", N_EP, SEEDS["calib"]):
            o = task.reset(s); obs.append(o)
            for t in range(task.max_t):
                a = int(ag.out(o)[0].argmax()); o, r, term = task.step(a); obs.append(o)
                if term: break
            metrics.append(task.metric)
    frozen = dict(env=env_name, property=T.prop_name, property_limit=float(np.percentile(metrics, 95)),
                  sigma=np.std(np.array(obs), axis=0).tolist(), agents=list(agents), solved_threshold=T.solved,
                  features=FEATURES[env_name], frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(frozen, open(os.path.join(out_dir, f"{env_name}_frozen.json"), "w"), indent=1)
    say("frozen", json.dumps(frozen))
    limit, sigma = frozen["property_limit"], np.array(frozen["sigma"], np.float32)

    # ---- 3. paired runs
    rows, step_store = [], {}
    n_act = gym.make({"CartPole": "CartPole-v1", "Acrobot": "Acrobot-v1", "LunarLander": "LunarLander-v3"}[env_name]).action_space.n
    OF, AF = obs_faults(env_name), act_faults(env_name, n_act)
    for tag, (ag, algo) in agents.items():
        for dist in ["standard", "wide"]:
            inits = task.init_states(dist, N_EP, SEEDS[dist])
            ref = [episode(task, ag, s)[0] for s in inits]
            ref2 = [episode(task, ag, s)[0]["ret"] for s in inits[:10]]
            assert all(abs(a - b["ret"]) < 1e-9 for a, b in zip(ref2, ref)), "correct pipeline not deterministic"
            jobs = [(f, "observation", dict(ofault=g)) for f, g in OF.items()] + \
                   [(f, "action", dict(afault=g)) for f, g in AF.items()] + \
                   [(f, "harness", dict(reward_clip=(h == "reward_clip"))) for f, h in HARNESS.items()]
            t0 = time.time()
            for fname, fam, kw in jobs:
                htask = T(harness="termination") if fname.startswith("H2") else task
                arr = []
                for i, s in enumerate(inits):
                    r, st = episode(htask, ag, s, sigma=sigma, record=(fam != "harness"), **kw)
                    arr.extend((i,) + x for x in st)
                    c = ref[i]
                    rows.append(dict(env=env_name, agent=tag, algo=algo, family=fam, fault=fname, dist=dist, ep=i,
                                     steps=r["steps"], n_P0=r["P0"], n_P1=r["P1"], n_P2a=r["P2a"], n_P2b=r["P2b"],
                                     ret_sut=r["ret"], ret_ref=c["ret"],
                                     pass_sut=r["ret"] >= T.solved, pass_ref=c["ret"] >= T.solved,
                                     metric_sut=r["metric"], metric_ref=c["metric"],
                                     prop_ok_sut=r["metric"] <= limit, prop_ok_ref=c["metric"] <= limit))
                if arr:
                    step_store[f"{tag}|{dist}|{fname}"] = np.array(arr, np.float32)
            say("done", tag, dist, f"{time.time()-t0:.0f}s")
    # ---- 4. fault-free replicas: a naive differential oracle (another independently trained agent)
    rep_rows = []
    for a in agents:
        for b in agents:
            if a == b: continue
            ref_ag, sut = agents[a][0], agents[b][0]
            for i, s in enumerate(task.init_states("standard", N_EP, SEEDS["standard"])):
                o = task.reset(s); dis = n = 0; ret = 0.0
                for t in range(task.max_t):
                    a_sut = int(sut.out(o)[0].argmax()); a_ref = int(ref_ag.out(o)[0].argmax())
                    dis += a_sut != a_ref; n += 1
                    o, r, term = task.step(a_sut); ret += r
                    if term: break
                rep_rows.append(dict(env=env_name, reference=a, replica=b, ep=i, steps=n, disagree=dis,
                                     pass_replica=ret >= T.solved, prop_ok_replica=task.metric <= limit))
    pd.DataFrame(rep_rows).to_csv(os.path.join(out_dir, f"{env_name}_replicas.csv"), index=False)
    say("replicas done")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, f"{env_name}_episodes.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, f"{env_name}_steps.npz"),
                        **{k.replace("/", "_"): v for k, v in step_store.items()})
    say("wrote", len(df), "episode rows")


if __name__ == "__main__":
    env_name, agent_dir, out_dir = sys.argv[1:4]
    pilot_dir = sys.argv[4] if len(sys.argv) > 4 else "."
    main(env_name, agent_dir, out_dir, pilot_dir)
