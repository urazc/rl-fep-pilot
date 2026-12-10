"""
Exact masking probability on a tiny stochastic MDP, checked against the paired simulation harness.

Corridor with states 0..6; the agent starts at 0 and the episode ends with reward 1 when it reaches 6, or
with reward 0 after T = 12 steps. Actions: move right (+1) or stay (0). With probability 0.2 the move is
disturbed: an intended +1 becomes -1, an intended 0 becomes +1 (a push). The correct policy moves right
everywhere except at observed state 4, where it waits for a push.
Observation fault: states 1 and 3 are read as 2 and 4 (an offset at two states).
  at state 1 the action is unchanged (decision masking); at state 3 the agent waits instead of moving.
Paired runs share the disturbance draw at each step (common random numbers), as in the pilot harness.

mu_P2 = Pr[chosen action unchanged | infected step];  mu_P3 = Pr[return unchanged | infected episode].
Exact values enumerate all 2^T disturbance sequences; the simulation estimates them from 100,000 paired episodes.
Usage: python exact_mu.py OUT_DIR
"""
import sys, os, itertools, json
import numpy as np

T, P_DIST, GOAL = 12, 0.2, 6
FAULT = {1: 2, 3: 4}


def policy(o): return 0 if o == 4 else 1


def step(s, a, disturbed):
    m = (-1 if a == 1 else 1) if disturbed else a
    return min(max(s + m, 0), GOAL)


def run(dist, faulty):
    """One episode under a fixed disturbance sequence; returns return, infected steps, masked infected steps."""
    s, inf, masked = 0, 0, 0
    for t in range(T):
        o = FAULT.get(s, s) if faulty else s
        a = policy(o)
        if faulty and s in FAULT:
            inf += 1; masked += (a == policy(s))
        s = step(s, a, dist[t])
        if s == GOAL: return 1, inf, masked
    return 0, inf, masked


def exact():
    p_inf = p_inf_ret_eq = 0.0; n_inf_steps = n_masked_steps = 0.0
    for dist in itertools.product([False, True], repeat=T):
        pr = np.prod([P_DIST if d else 1 - P_DIST for d in dist])
        rf, inf, masked = run(dist, True); rc, _, _ = run(dist, False)
        if inf:
            p_inf += pr; p_inf_ret_eq += pr * (rf == rc)
            n_inf_steps += pr * inf; n_masked_steps += pr * masked
    return dict(mu_P2=n_masked_steps / n_inf_steps, mu_P3=p_inf_ret_eq / p_inf, p_infected=p_inf)


def simulate(n=100_000, seed=2026):
    rng = np.random.default_rng(seed); inf_eps = eq = inf_steps = masked_steps = 0
    for _ in range(n):
        dist = rng.random(T) < P_DIST
        rf, inf, masked = run(dist, True); rc, _, _ = run(dist, False)
        if inf:
            inf_eps += 1; eq += (rf == rc); inf_steps += inf; masked_steps += masked
    p3 = eq / inf_eps; se3 = np.sqrt(p3 * (1 - p3) / inf_eps)
    return dict(mu_P2=masked_steps / inf_steps, mu_P3=p3, mu_P3_ci95=[p3 - 1.96 * se3, p3 + 1.96 * se3],
                infected_episodes=inf_eps, episodes=n)


if __name__ == "__main__":
    e, s = exact(), simulate()
    out = dict(exact=e, simulated=s)
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(sys.argv[1], "exact_mu.json"), "w"), indent=1)
