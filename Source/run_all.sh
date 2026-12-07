#!/usr/bin/env bash
# Reproduce all pilot results from the archived models.
set -euo pipefail
python fep_experiment.py   > results_stdout.txt
python followup.py         > followup_stdout.txt
python f1_termination.py   > f1_termination_stdout.txt
python analyse.py          > analysis_stdout.txt
python proposal_numbers.py > proposal_numbers_stdout.txt
echo "Done. See *_stdout.txt and *.csv"
