"""Why do F1 (angle sign flipped) episodes end early? Records the terminal state."""
import numpy as np, gymnasium as gym
src = open("fep_experiment.py").read().split("# ---------------------------------------------------------------- 1. reference")[0]
exec(src)
fault = FAULTS["F1 angle sign"][0]
for dname, inits in DISTS.items():
    by_angle = by_pos = 0; lens = []
    for s in inits:
        env = gym.make("CartPole-v1").unwrapped; env.reset(seed=0); env.state = s.astype(np.float64).copy()
        o = s.copy(); prev = o.copy()
        for t in range(MAX_T):
            a = int(qvals(fault(o, prev))[0].argmax()); prev = o
            o, r, term, trunc, _ = env.step(a)
            if term: break
        lens.append(t + 1)
        by_angle += abs(o[2]) > env.theta_threshold_radians; by_pos += abs(o[0]) > env.x_threshold
    print(f"{dname}: median length {np.median(lens):.0f}, ended by pole angle {by_angle}/100, by cart position {by_pos}/100")
