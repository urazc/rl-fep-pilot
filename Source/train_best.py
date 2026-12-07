"""Train DQN on CartPole-v1, keep the best checkpoint by periodic evaluation. Usage: python train_best.py SEED STEPS"""
import sys, numpy as np, gymnasium as gym, torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy
seed, steps = int(sys.argv[1]), int(sys.argv[2])
torch.set_num_threads(1)
m = DQN("MlpPolicy", gym.make("CartPole-v1"), learning_rate=2.3e-3, batch_size=64, buffer_size=100000,
        learning_starts=1000, gamma=0.99, target_update_interval=10, train_freq=256,
        gradient_steps=128, exploration_fraction=0.16, exploration_final_eps=0.04,
        policy_kwargs=dict(net_arch=[256, 256]), seed=seed, verbose=0)
cb = EvalCallback(Monitor(gym.make("CartPole-v1")), n_eval_episodes=10, eval_freq=4000,
                  best_model_save_path=f"best_seed{seed}", deterministic=True, verbose=0)
m.learn(steps, callback=cb)
b = DQN.load(f"best_seed{seed}/best_model")
mean, std = evaluate_policy(b, Monitor(gym.make("CartPole-v1")), n_eval_episodes=30, deterministic=True)
print(f"seed={seed} best_eval30={mean:.1f}+-{std:.1f}", flush=True)
