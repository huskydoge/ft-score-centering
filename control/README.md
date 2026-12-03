# Score centering in neural control

Control experiments of the report (Section "Score Centering in Control" and its appendix), by Tianjie Zhang.
The actor learns from a rolling snapshot of itself $L$ updates old (`SnapshotRing`, `src/sc_rl/rollouts.py`):
$L{=}4$ on Hopper-v5 and $L{=}16$ on LunarLander-v3, one Adam step per fresh batch, no replay. Runs are
preregistered: each driver freezes its run manifest (with sha256 hashes of the design, matrix and training code)
before the first run and refuses to launch if any of them changed.

## Reproducing the report

Set up the environment as under Install below, then run from this directory:

| Report item | Runs | Analysis |
|---|---|---|
| Tab. control ($\Delta$AUC, 2,180-run main matrix over critic quality and clip $c$) | `scripts/next_phase/run_next.py confirm` (`configs/next_phase/`) | `scripts/consolidate/control_evidence.py --out results/consolidated` |
| App. learning-rate follow-up, X1 to X3 | `scripts/next_phase/run_lr.py`, `run_x.py`, `run_x3.py` (`configs/next_phase_lr/`, `next_phase_x*/`) | `scripts/consolidate/control_evidence.py`; `scripts/next_phase/analyze_x1.py`, `analyze_x3.py`, `hopper_lr_paired.py` |
| App. X4 (preregistered: does SC widen the usable learning rate?) | `scripts/next_phase/run_x4.py run` (`configs/next_phase_x4/`) | `scripts/next_phase/analyze_x4.py`, then `control_evidence.py` |
| Tab. absolute AUC and percent-of-gap effects | (runs above) | `scripts/consolidate/control_evidence.py` -> `results/consolidated/control_cells.json` |
| Fig. learning curves at a shared rate | (runs above) | `scripts/consolidate/control_figures.py` -> `results/consolidated/figures/fig_speed_vs_final_curves.pdf` |
| Tab. rerun with the subtracted term logged (100 runs, seeds 900-909) | `python ctrl_1203/run_ctrl.py run --max-jobs 120` (Slurm: `sbatch ctrl_1203/ctrl.sbatch`) | `python ctrl_1203/aggregate.py --md lr.md --csv lr.csv` |

Raw run directories (`results/**/runs/`) are not in the repository; the analysis scripts recompute every number
from them.

---

## Original harness notes


Research harness for **score centering (SC)** in small non-language RL. Contract: `experiment_plan.yaml`.

## Install

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock   # exact pinned versions
uv pip install --python .venv/bin/python --no-deps -e .
```

## Pipeline

```bash
python reference/oracle_checks.py                 # NumPy identities + 3-action counterexample
python -m pytest tests -q                         # scientific acceptance tests (PROPOSAL §11)
python scripts/run_oracles.py --config experiment_plan.yaml       # Layer A oracles -> results/oracles, gate
python scripts/pilot.py --config experiment_plan.yaml             # throughput, gates, lr/lag selection, freeze
python scripts/run_suite.py --config experiment_plan.yaml --phase core --gpus 0,1 --dry-run
python scripts/run_suite.py --config experiment_plan.yaml --phase core --gpus 0,1
python scripts/run_suite.py --config experiment_plan.yaml --phase distortion --gpus 0,1
python scripts/run_suite.py --config experiment_plan.yaml --phase transfer --gpus 0,1
python scripts/build_report.py --results results --output results/report.md
```

`run_suite.py` checks the oracle gate, pilot gates, frozen preregistration/manifest hashes, phase
prerequisites, devices (≤ 2 slots, one run per slot, no DDP) and the remaining budget; re-invoking it
resumes interrupted runs under the same run id.

## Layout

| path | role |
|---|---|
| `src/sc_rl/estimators.py` | PG / IS / TIS / SC / weighted SC losses, Gaussian centres, KL, ESS |
| `src/sc_rl/policies.py` | categorical and tanh-Gaussian MLP actors, independent critic |
| `src/sc_rl/rollouts.py` | complete episodes, snapshot ring, recorded behaviour distributions, distortion |
| `src/sc_rl/harness.py` | run spec, eval schedule, checkpoint/resume, per-session resource records |
| `src/sc_rl/train_mc.py` | matched MC trainer for PG, SC, TIS, TIS SC (+ IS oracle) |
| `src/sc_rl/train_vtrace.py`, `train_ppo.py` | native V-trace and PPO references |
| `src/sc_rl/oracles*.py` | exact bandit, Gaussian and finite-MDP oracles |
| `src/sc_rl/scheduler.py` | run planning, ledger, forecast, two-worker executor |
| `src/sc_rl/analysis.py` | AUC, paired effects, sign-flip tests, Holm, degradation events |
| `src/sc_rl/envs/` | QueueSwitch-v0 (+ heuristics), Gymnasium batch wrapper (Reacher-v5), symbolic MiniGrid |
| `configs/` | pilot resolutions, gates, anchors, preregistration, run manifest (+ sha256) |
| `results/` | runs (metrics/eval JSONL, checkpoints, resources), oracles, pilot, figures, report |

Each run directory `results/runs/<run_id>/` holds `manifest.json`, `metrics.jsonl` (one record per
learner update), `eval.jsonl`, `status.json`, `checkpoints/{initial,middle,final,latest}.pt`,
sampled rollout batches and `resources/session_*.json`.
