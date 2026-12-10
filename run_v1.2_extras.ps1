# v1.2 additions (WP2 and oracle feasibility). Needs results_v1.1 from run_all_v1.1.ps1. About 15 minutes.
python predict_masking.py results_v1.1 | Tee-Object -FilePath results_v1.1\predict_masking_stdout.txt
python exact_mu.py results_v1.1 | Tee-Object -FilePath results_v1.1\exact_mu_stdout.txt
python mr_oracle.py results_v1.1 | Tee-Object -FilePath results_v1.1\mr_oracle_stdout.txt
