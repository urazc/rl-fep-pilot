#!/usr/bin/env bash
# Extended FEP pilot (v1.1): train, gate, calibrate, run and analyse. About 2-3 hours on a 2-core laptop.
# Run from the repository folder after: pip install -r requirements.txt
set -e
OUT=results_v1.1
mkdir -p $OUT/agents

# 1. train the new agents. The archived agents in results_v1.1/agents are reused (training is skipped
#    for any agent whose best_model.zip exists). Delete that folder to retrain from scratch: about 1 h,
#    and retrained agents are not bit-identical across machines, so numbers can differ slightly.
#    (two queues in parallel; CartPole DQN agents come from v1.0: best_seed*/)
python train_multi.py $OUT/agents LunarLander:ppo:1 Acrobot:dqn:1 Acrobot:dqn:2 Acrobot:dqn:3 CartPole:ppo:1 > $OUT/agents/queueA.log 2>&1 &
python train_multi.py $OUT/agents Acrobot:ppo:1 LunarLander:dqn:1 LunarLander:dqn:2 LunarLander:dqn:3 LunarLander:a2c:1 Acrobot:a2c:1 CartPole:a2c:1 > $OUT/agents/queueB.log 2>&1 &
wait

# 2-4. gate, calibrate (frozen.json), paired fault runs and replicas, one environment per process
python fep_multi.py CartPole $OUT/agents $OUT . > $OUT/CartPole_stdout.txt 2>&1 &
python fep_multi.py Acrobot $OUT/agents $OUT . > $OUT/Acrobot_stdout.txt 2>&1 &
wait
python fep_multi.py LunarLander $OUT/agents $OUT . > $OUT/LunarLander_stdout.txt 2>&1

# 5. analysis
python analyse_multi.py $OUT | tee $OUT/analysis_stdout.txt

# 6. figure
python fig_multi.py $OUT
