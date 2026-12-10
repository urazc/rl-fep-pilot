# v1.3 additions. Needs results_v1.1 (run_all_v1.1.ps1). About 20 minutes.
python predict_masking.py results_v1.1 | Tee-Object -FilePath results_v1.1\predict_masking_stdout.txt
python replay_quantisation.py results_v1.1 | Tee-Object -FilePath results_v1.1\replay_quantisation_stdout.txt
python power_h1.py results_v1.1 | Tee-Object -FilePath results_v1.1\power_h1_stdout.txt
python real_bug_vecnormalize.py results_v1.1\vecnorm | Tee-Object -FilePath results_v1.1\vecnorm_stdout.txt
