# v1.4 addition: replay of Stable-Baselines3 issue 181 (evaluation on the normalised reward).
# Needs results_v1.1\vecnorm from run_v1.3_extras.ps1. About 6 minutes.
python real_bug_eval_reward.py results_v1.1\vecnorm results_v1.1\evalrew | Tee-Object -FilePath results_v1.1\evalrew_stdout.txt
