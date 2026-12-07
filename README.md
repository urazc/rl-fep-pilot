# Failed error propagation in RL agents: a controlled CartPole pilot

Reproducible pilot study (v1.0.0, 7 December 2026). Code under the MIT licence (`LICENSE`); cite via `CITATION.cff`.

Pilot study for a research proposal on revealing masked faults in reinforcement learning agents.
One frozen DQN agent runs through a correct and a faulty observation pipeline that share weights;
labels are produced per fault × test input × observation point. Results are reported in `fep_pilot.pdf`.

## Environment
- Python 3.13.18, CPU only. Package versions in `requirements.txt`
  (`pip install -r requirements.txt`).
- Gymnasium CartPole-v1: +1 reward per step, truncated at 500 steps.

## Reproduce
```
bash run_all.sh      # Linux/macOS
.\run_all.ps1        # Windows PowerShell
```
Uses the archived models; about 6 minutes on 2 CPU cores. Reproduced on Linux (clean folder, all result
files identical) and on Windows (see below).
To retrain the agents from scratch as well (about 20 minutes; DQN training is not bit-for-bit
deterministic across machines, so retrained agents may differ slightly):
```
python train.py 0 120000
for s in 1 2 3 4 5 6; do python train_best.py $s 120000; done      # bash
foreach ($s in 1..6) { python train_best.py $s 120000 }             # PowerShell
```

## Running on Windows
`run_all.sh` needs bash; in PowerShell use `.\run_all.ps1` instead (if scripts are blocked, first run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`). Close any result CSV open in Excel first:
Windows locks open files.
Results match Linux except that one or two episodes can differ slightly: PyTorch uses different
maths libraries on each platform, so Q-values can differ in the last decimal places, and where two
actions are almost tied an occasional action changes (observed: 376,100 instead of 376,105 infected
steps). All numbers quoted in the proposal are unchanged.

## Files
| File | What it is |
|---|---|
| `train.py`, `train_best.py` | DQN training (rl-zoo hyperparameters); `train_best.py` keeps the best checkpoint |
| `dqn_seed0.zip`, `best_seed*/best_model.zip` | The seven trained agents. Reference = `best_seed4` (largest margin to the track edge); the other six are fault-free replicas |
| `fep_experiment.py` | Main experiment: 6 faults × 2 test distributions × 100 episodes, replicas, step labels, predictor AUCs |
| `followup.py` | Paired runs, exact McNemar tests, state divergence, μ_act calibration, independent validation on 200 fresh starts |
| `f1_termination.py` | Why F1 episodes end early (terminal state) |
| `analyse.py` | Wilson intervals, the paired McNemar test for F3, and the pilot-note figure |
| `proposal_numbers.py` | Prints every pilot number quoted in the EPSRC Vision and Approach, section by section (`proposal_numbers_stdout.txt`) |
| `initial_states.csv` | All 400 initial states: `standard` (100), `wide` (100), `validation_wide` (200, seed 2026, threshold fixed at 1.6 before running) |
| `labels_per_step.csv.gz` | One row per step: fault, distribution, episode, infection at P0/P1, action change at P2, margin, boundary distances |
| `results_episodes.csv`, `results_steps.csv`, `results_replicas.csv` | Main-run summaries |
| `followup_*.csv` | Follow-up results; `followup_paired_episodes.csv` has one row per paired episode |
| `*_stdout.txt` | Console output of each script, as run |

## Where the numbers come from
For the EPSRC Vision and Approach: run `python proposal_numbers.py`. For the pilot note (`fep_pilot.pdf`):
| Claim in `fep_pilot.pdf` | Source |
|---|---|
| F3 wide: 18 / 0 / 1 / 81, McNemar p = 7.6e-6 | `followup_paired_summary.csv`, `analysis_stdout.txt` |
| Validation: F3 36 / 0 / 7, p = 2.9e-11; F4 7 failures | `followup_independent_validation.csv` |
| Replica disagreement 27–50 % | `results_replicas.csv` |
| μ_act calibration table | `followup_mu_act_calibration.csv` |
| State divergence table | `followup_paired_summary.csv` |
| P1: 5 of 376,105 infected steps changed Q by ≤ 1e-6 | `labels_per_step.csv.gz` (column `inf_P1`) |

## Known limits
One environment, one algorithm, one reference agent, six hand-chosen faults. The positional constraint
(|x| ≤ 1.6) and the reference agent were chosen after an earlier 5-episode smoke run. Exploratory results.
