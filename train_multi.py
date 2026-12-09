"""
Train the agents for the extended FEP pilot (v1.1).

Hyperparameters follow rl-baselines3-zoo (hyperparams/{dqn,ppo,a2c}.yml) for each task, except that
observation normalisation (VecNormalize) is not used, so that the agent's network input is the raw
environment observation, as in the original pilot. During training the model is evaluated every
`eval_freq` steps on 10 deterministic episodes of a separate evaluation environment and the best
model is kept (the same model selection as train_best.py). Fault injection plays no part in training.

Usage: python train_multi.py OUT_DIR JOB [JOB ...]      where JOB = env:algo:seed, e.g. Acrobot:dqn:1
"""
import os, sys, time, json
import numpy as np, torch, gymnasium as gym
from stable_baselines3 import DQN, PPO, A2C
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.utils import get_linear_fn

torch.set_num_threads(1)

ENV_IDS = {"CartPole": "CartPole-v1", "Acrobot": "Acrobot-v1", "LunarLander": "LunarLander-v3"}

def lin(v):  # rl-zoo "lin_<v>" schedule
    return lambda progress: progress * v

HP = {
    ("CartPole", "ppo"): dict(n_envs=8, steps=100_000, kw=dict(n_steps=32, batch_size=256, gae_lambda=0.8, gamma=0.98,
                              n_epochs=20, ent_coef=0.0, learning_rate=lin(1e-3), clip_range=lin(0.2))),
    ("CartPole", "a2c"): dict(n_envs=8, steps=500_000, kw=dict(ent_coef=0.0)),
    ("Acrobot", "dqn"): dict(n_envs=1, steps=100_000, kw=dict(learning_rate=6.3e-4, batch_size=128, buffer_size=50_000,
                             learning_starts=0, gamma=0.99, target_update_interval=250, train_freq=4, gradient_steps=-1,
                             exploration_fraction=0.12, exploration_final_eps=0.1, policy_kwargs=dict(net_arch=[256, 256]))),
    ("Acrobot", "ppo"): dict(n_envs=16, steps=1_000_000, kw=dict(n_steps=256, gae_lambda=0.94, gamma=0.99, n_epochs=4, ent_coef=0.0)),
    ("Acrobot", "a2c"): dict(n_envs=16, steps=500_000, kw=dict(ent_coef=0.0)),
    ("LunarLander", "dqn"): dict(n_envs=1, steps=100_000, kw=dict(learning_rate=6.3e-4, batch_size=128, buffer_size=50_000,
                                 learning_starts=0, gamma=0.99, target_update_interval=250, train_freq=4, gradient_steps=-1,
                                 exploration_fraction=0.12, exploration_final_eps=0.1, policy_kwargs=dict(net_arch=[256, 256]))),
    ("LunarLander", "ppo"): dict(n_envs=16, steps=1_000_000, kw=dict(n_steps=1024, batch_size=64, gae_lambda=0.98, gamma=0.999,
                                 n_epochs=4, ent_coef=0.01)),
    ("LunarLander", "a2c"): dict(n_envs=8, steps=200_000, kw=dict(gamma=0.995, n_steps=5, learning_rate=lin(0.00083), ent_coef=1e-5)),
}
ALGO = {"dqn": DQN, "ppo": PPO, "a2c": A2C}


def train(out, env, algo, seed):
    tag = f"{env}_{algo}_s{seed}"
    d = os.path.join(out, tag); os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, "best_model.zip")):
        print("skip (exists)", tag, flush=True); return
    hp = HP[(env, algo)]
    venv = make_vec_env(ENV_IDS[env], n_envs=hp["n_envs"], seed=seed)
    eval_env = make_vec_env(ENV_IDS[env], n_envs=1, seed=10_000 + seed)
    eval_freq = max(1, (hp["steps"] // 40) // hp["n_envs"])      # about 40 evaluations per run
    cb = EvalCallback(eval_env, n_eval_episodes=10, eval_freq=eval_freq, deterministic=True,
                      best_model_save_path=d, log_path=d, verbose=0)
    model = ALGO[algo]("MlpPolicy", venv, seed=seed, device="cpu", verbose=0, **hp["kw"])
    t0 = time.time()
    model.learn(total_timesteps=hp["steps"], callback=cb)
    model.save(os.path.join(d, "final_model"))
    info = dict(env=env, algo=algo, seed=seed, steps=hp["steps"], n_envs=hp["n_envs"],
                minutes=round((time.time() - t0) / 60, 1), best_eval_mean_reward=float(cb.best_mean_reward))
    json.dump(info, open(os.path.join(d, "train_info.json"), "w"), indent=1)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    out = sys.argv[1]
    for job in sys.argv[2:]:
        e, a, s = job.split(":")
        train(out, e, a, int(s))
