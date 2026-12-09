# Extended FEP pilot (v1.1) for Windows PowerShell. About 2-3 hours on a 2-core laptop.
# Run from the repository folder, inside the activated virtual environment, after:
#   pip install -r requirements.txt
$ErrorActionPreference = "Continue"
$OUT = "results_v1.1"
New-Item -ItemType Directory -Force -Path "$OUT\agents" | Out-Null

# 1. train the new agents. The archived agents in results_v1.1/agents are reused (training is skipped
#    for any agent whose best_model.zip exists). Delete that folder to retrain from scratch: about 1 h,
#    and retrained agents are not bit-identical across machines, so numbers can differ slightly.
#    (two queues in parallel; CartPole DQN agents come from v1.0: best_seed*\)
$a = Start-Process python -ArgumentList "train_multi.py $OUT\agents LunarLander:ppo:1 Acrobot:dqn:1 Acrobot:dqn:2 Acrobot:dqn:3 CartPole:ppo:1" -RedirectStandardOutput "$OUT\agents\queueA.log" -RedirectStandardError "$OUT\agents\queueA.err" -NoNewWindow -PassThru
$b = Start-Process python -ArgumentList "train_multi.py $OUT\agents Acrobot:ppo:1 LunarLander:dqn:1 LunarLander:dqn:2 LunarLander:dqn:3 LunarLander:a2c:1 Acrobot:a2c:1 CartPole:a2c:1" -RedirectStandardOutput "$OUT\agents\queueB.log" -RedirectStandardError "$OUT\agents\queueB.err" -NoNewWindow -PassThru
$a.WaitForExit(); $b.WaitForExit()

# 2-4. gate, calibrate (frozen.json), paired fault runs and replicas
$c = Start-Process python -ArgumentList "fep_multi.py CartPole $OUT\agents $OUT ." -RedirectStandardOutput "$OUT\CartPole_stdout.txt" -RedirectStandardError "$OUT\CartPole_stderr.txt" -NoNewWindow -PassThru
$d = Start-Process python -ArgumentList "fep_multi.py Acrobot $OUT\agents $OUT ." -RedirectStandardOutput "$OUT\Acrobot_stdout.txt" -RedirectStandardError "$OUT\Acrobot_stderr.txt" -NoNewWindow -PassThru
$c.WaitForExit(); $d.WaitForExit()
python fep_multi.py LunarLander "$OUT\agents" $OUT . > "$OUT\LunarLander_stdout.txt"

# 5. analysis
python analyse_multi.py $OUT | Tee-Object -FilePath "$OUT\analysis_stdout.txt"

# 6. figure
python fig_multi.py $OUT
