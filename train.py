"""Train DQN agents on CartPole-v1 (rl-zoo hyperparameters). Usage: python train.py SEED"""
import sys, time, numpy as np, gymnasium as gym, torch
from stable_baselines3 import DQN
from stable_baselines3.common.evaluation import evaluate_policy
seed = int(sys.argv[1]); steps = int(sys.argv[2]) if len(sys.argv) > 2 else 60000
torch.set_num_threads(1)
env = gym.make("CartPole-v1")
m = DQN("MlpPolicy", env, learning_rate=2.3e-3, batch_size=64, buffer_size=100000,
        learning_starts=1000, gamma=0.99, target_update_interval=10, train_freq=256,
        gradient_steps=128, exploration_fraction=0.16, exploration_final_eps=0.04,
        policy_kwargs=dict(net_arch=[256, 256]), seed=seed, verbose=0)
t = time.time(); m.learn(steps)
mean, std = evaluate_policy(m, gym.make("CartPole-v1"), n_eval_episodes=20, deterministic=True)
m.save(f"dqn_seed{seed}")
print(f"seed={seed} steps={steps} eval={mean:.1f}+-{std:.1f} time={time.time()-t:.0f}s")
