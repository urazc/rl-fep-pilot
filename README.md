# Failed error propagation in RL agents: a controlled pilot on CartPole, Acrobot and LunarLander

Reproducible pilot study (v1.1.0, 9 December 2026; v1.0.0, 7 December 2026, was the CartPole stage alone). Code under the MIT licence (`LICENSE`); cite via `CITATION.cff`.

Pilot study for a research proposal on revealing masked faults in reinforcement learning agents.
One frozen DQN agent runs through a correct and a faulty observation pipeline that share weights;
labels are produced per fault × test input × observation point. Results are reported in `fep_pilot.pdf`.

## v1.1: extended pilot (three environments, three algorithms, three fault families)

Same design as v1.0 (frozen weights, correct and faulty pipelines, a shadow correct pipeline for
ground truth, paired runs from the same initial states), generalised in `fep_multi.py`:

- **Environments:** CartPole-v1, Acrobot-v1, LunarLander-v3 (Box2D; `box2d` and `pygame` added to `requirements.txt`).
- **Agents:** DQN (three seeds), PPO and A2C per environment, rl-baselines3-zoo hyperparameters without
  observation normalisation (`train_multi.py`). CartPole's DQN agents are the v1.0 agents (`best_seed*`).
- **Quality gate, before any fault:** mean return on 100 held-out episodes must reach Gymnasium's
  'solved' score (CartPole 475, Acrobot −100, LunarLander 200). 12 agents are kept; LunarLander's
  A2C and two of its DQN agents did not and are left out (`results_v1.1/*_gate.csv`).
- **Property limits, frozen before any fault run:** 95th percentile of the property metric over 100
  fault-free calibration episodes (`results_v1.1/*_frozen.json`). Illustrative, not validated safety limits.
- **Faults per environment:** six observation faults (O1 sign flip, O2 offset +0.3 sd, O3 scale ×0.7,
  O4 stale feature, O5 stuck feature, O6 swapped pair), three action-decoding faults (A1 one-step delay,
  A2 swapped actions, A3 highest action decoded as the next one), two harness faults (H1 reward clipped
  to [−1, 1] in return accounting, H2 termination condition off). Features per environment: `FEATURES` in `fep_multi.py`.
- **Runs:** 100 standard + 100 wide initial states per agent × fault; 26,400 paired episodes in all,
  plus fault-free replica runs (each kept agent against each other agent of its environment).

### Reproduce v1.1
```
bash run_all_v1.1.sh      # Linux/macOS
.\run_all_v1.1.ps1        # Windows PowerShell
```
Reuses the archived agents in `results_v1.1/agents` (about 15 minutes on 2 CPU cores) and rewrites
every file in `results_v1.1`. With the archived agents all result files were reproduced byte for byte in
a clean folder on Linux. To retrain from scratch, delete `results_v1.1/agents` first (about 1 hour more;
retrained agents are not bit-identical across machines, so numbers can differ slightly).

### v1.1 files
| File | What it is |
|---|---|
| `train_multi.py` | Trains one or more agents (`env:algo:seed`), keeps the best evaluated checkpoint |
| `fep_multi.py` | Gate, calibration (frozen limits), paired fault runs and fault-free replicas for one environment |
| `analyse_multi.py` | Per-cell and pooled summaries, Wilson intervals, exact McNemar tests with Holm correction, proposal table |
| `fig_multi.py` | `fig_masked_by_return.png` |
| `results_v1.1/<env>_episodes.csv` | One row per agent × fault × distribution × episode, with every label (P0, P1, P2a, P2b counts; returns; verdicts; property) |
| `results_v1.1/<env>_steps.npz` | Per-step labels (episode, P0, P1, P2a, P2b, SUT margin), one array per agent / distribution / fault |
| `results_v1.1/<env>_replicas.csv` | Fault-free replicas: step disagreement with each other agent |
| `results_v1.1/summary_multi.csv`, `summary_families.csv`, `replicas_summary.csv`, `proposal_table.csv` | Summaries |
| `results_v1.1/agents/` | The trained agents with evaluation curves and `train_info.json`; `training_log_queue*.txt` |

### Where the v1.1 numbers in the proposal come from
| Claim | Source |
|---|---|
| Decisions changed, changed yet both runs 'solved', property cells (Holm), replica step disagreement | `results_v1.1/proposal_table.csv` |
| 21,600 paired episodes with observation and action faults | `results_v1.1/analysis_stdout.txt` |
| Property flags among masked episodes: 11 %, 5 %, 0.2 % | `proposal_table.csv`, column `P4_flag_rate_in_changed_but_passed` |
| Harness faults: ≤ 2.4 % of verdicts changed in CartPole and Acrobot | `analysis_stdout.txt` (harness section) |
| Per agent and fault: 0–100 % | `summary_multi.csv`, column `changed_but_passing` |

## v1.0 (CartPole stage)

### Environment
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
