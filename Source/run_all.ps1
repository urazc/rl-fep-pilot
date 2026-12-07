# Reproduce all pilot results from the archived models (Windows PowerShell).
# Run from this folder with the virtual environment active:  .\run_all.ps1
$ErrorActionPreference = "Stop"
python fep_experiment.py   > results_stdout.txt
python followup.py         > followup_stdout.txt
python f1_termination.py   > f1_termination_stdout.txt
python analyse.py          > analysis_stdout.txt
python proposal_numbers.py > proposal_numbers_stdout.txt
Write-Output "Done. See *_stdout.txt and *.csv"
