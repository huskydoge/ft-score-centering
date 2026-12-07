# Reproducing the report

All FT experiments ran in fp32 on single NVIDIA H200 GPUs, one run per GPU.
Outputs go to `outputs/fbt_rl/nanochat/<study>/<run>/` (`metrics.jsonl`, `train.log`, `last.pt`).

## Checkpoints

1. Download the public nanochat d20 checkpoint `nanochat-students/mid-d20` (a directory with `model_*.pt`,
   `meta_*.json` and `tokenizer.pkl`) to `outputs/fbt_rl/hf/mid-d20`. Every FT here reuses its config and tokenizer.
2. Download our FT checkpoints, or train them yourself.

```bash
huggingface-cli download huskydoge/fbt-sft-ckpts --local-dir outputs/fbt_rl/nanochat   # sft-k3/, sft-k3-cont/
```

They come from $K{=}3$ supervised fine-tuning on Reasoning Gym `chain_sum`:

```bash
uv run python -m ft.sft_nanochat --config ft/configs/sft-nanochat.yaml        # -> sft-k3 (sampler-side runs)
uv run python -m ft.sft_nanochat --config ft/configs/sft-nanochat-cont.yaml   # -> sft-k3-cont (all other FT runs)
```

A checkpoint directory (`fbt.pt`, `source.json`) records the path it started from; when that path does not
exist, loading falls back to `outputs/fbt_rl/hf/mid-d20` (or `$FT_NANOCHAT_BASE`) for the config and tokenizer.

## Running a study

A run list holds one run per line, `name overrides...`, applied on top of `ft/configs/rl-nanochat.yaml`:

```bash
bash ft/run_list.sh ft/runs/final/b3-weight-offset.txt outputs/fbt_rl/nanochat/ft-final           # one GPU, in order
sbatch --export=ALL,JOBS=ft/runs/final/b3-weight-offset.txt,OUT=outputs/fbt_rl/nanochat/ft-final \
  ft/slurm/node-ft.sbatch                                                                         # 8 GPUs, one run each
```

The main options of `ft.rl_nanochat` (documented at the top of [`ft/rl_nanochat.py`](ft/rl_nanochat.py)):
`method.likelihood` (`exact`, `kpass`, `replay`), `method.passes` ($K$), `method.tis` (clip $c$),
`method.center` (SC), `method.center_gate` (`entry` or `token`, for SC under PPO), `rl.baseline`
(`group` or `batch`), `rl.staleness` (lag), `rl.logit_noise`, `rl.weight_noise` (fixed offset),
`sampler.*` (quantized sampler), `rl.epochs` (batch reuse with PPO's clip), `rl.advantage=critic` (PPO with
a value head), `bias.decompose` and `bias.accumulate` (gradient diagnostics against the exact gradient).
Three options serve the long-response and state-precision studies: `rl.ignore_stop` (sample a fixed $T$ tokens past
the stop token), `rl.sample_chunk` (sample in chunks to bound memory at long $T$) and `method.state_quant`
(`bf16`, `fp8`, `int8`, `int4`: quantize the stored states after sampling, as a narrow link would carry them;
`sampler.*` instead quantizes inside the sampler). Each step also logs `bytes/states` and `bytes/topk`.

## Report item to runs and scripts

Study folders are under `outputs/fbt_rl/nanochat/`; analysis scripts take the `outputs` directory as their argument.

| Report item | Runs (folder) | Numbers and figure |
|---|---|---|
| Fig. K sweep, Fig. reward per compute, Tab. trainer cost | `ft/runs/midway/e1-likelihood-sweep.txt` (`ft-e1`, 110 runs, 5 seeds) | `ft/analysis/e1_summary.py`, `ft/analysis/reward_vs_compute.py`; memory and time: `ft/profile_memory.py`; figures: `paper/figures.ipynb` |
| Fig. error split (K sweep, lag) | `ft/runs/midway/e2-decompose-e3-logit-noise.txt`, `ft-e2-*` lines (`ft-e2e3`) | `ft/analysis/midway_summary.py`; figure: `paper/figures.ipynb` |
| Fig. error split (logit noise panel) | same file, `ft-e3-*` lines, plus `ft/runs/midway/followup.txt`; noise scale from `ft/calibrate_noise.py` | `ft/analysis/midway_summary.py` |
| Fig. clip sweep under replay (group baseline) | `ft/runs/replay/clip-sweep.txt` (`ft-sc-replay`) | `ft/analysis/replay_summary.py`, `ft/analysis/export.py` -> `results/block0_*`; figure: `paper/figures.ipynb` |
| Fig. clip sweep (batch baseline), App. extra seeds, KL | `ft/runs/final/b1-batch-grid-b2-kpass-lag.txt`, `ft-b1-*` lines, and `ft/runs/final/extra-seeds.txt` (`ft-final`) | `ft/analysis/tables.py`, `ft/analysis/export.py` -> `results/block1_batch_grid_*`, `ft/analysis/kl_curves.py` |
| App. accumulated drift | `ft/runs/final/b5-accumulation.txt` (`ft-final`) | `ft/analysis/accumulate.py` -> `results/block1_accumulation_*` |
| App. GRPO $K{=}1$ under lag | `ft-b2-*` lines of `ft/runs/final/b1-batch-grid-b2-kpass-lag.txt` (`ft-final`) | `ft/analysis/tables.py` -> `results/block2_kpass_lag_*` |
| App. fixed sampler-weight offset | `ft/runs/final/b3-weight-offset.txt` (`ft-final`) | `ft/analysis/tables.py` -> `results/block3_weight_offset_*` |
| App. hidden-state replay vs $K$-pass under lag (Tab. lag) | `ft/runs/final/t1-kpass-replay-lag.txt` (`ft-todo`, 96 runs); replay and $K{=}1$ at lags 8/32 also from `ft-final` and `ft-sc-replay` | `ft/analysis/additions.py` -> `results/block6_kpass_replay_lag_*`; tables: `ft/analysis/additions_tables.py` |
| App. clip sweep without hidden-state replay (Tab. clip sweep, $K{=}1,2$) | `ft/runs/final/t2-clip-sweep.txt` (`ft-todo`, 72 runs) | `ft/analysis/additions.py` -> `results/block7_clip_sweep_*` |
| Sec. trainer time and App. long responses (Tab. long $T$, break-even bandwidth) | `ft/runs/final/t3-fixed-length.txt` (`ft-todo3`, 18 runs; $T{=}1024$ runs one per GPU with `ft/slurm/one-run.sbatch`) | `ft/analysis/additions.py` -> `results/block8_fixed_length_*`, `results/fixed_length_curves/`; length check: `ft/analysis/fixed_length_lengths.py` |
| App. quantized states (Tab. state precision) | `ft/runs/final/sq-state-quant.txt` (`ft-todo-sq`, 24 runs) | `ft/analysis/additions.py` -> `results/block9_state_quant_*` |
| App. PPO with SC under replay | `ft/runs/replay/ppo-replay.txt` (`ft-sc-replay`), `ft-ppo-replay1-sc-token-*` lines of `ft/runs/final/extra-seeds.txt` | `ft/analysis/export.py` -> `results/block0_ppo_replay_*`; gating toy: `python -m ft.analysis.ppo_center_toy` |
| Fig. sampler probes | `uv run python -m ft.mismatch_probe --config ft/configs/probes.yaml --stage natural` (and the other stages in `probes.yaml`) | `python -m ft.analysis.summarize_probes <stage dir>`; figure: `paper/figures.ipynb` |
| Tab. sampler RL, Fig. accuracy differences (8-bit) | `ft/runs/reuse/rl-sampler-mismatch-runs.yaml` with `ft/slurm/sampler_mismatch.sbatch` (`rl-sampler`) | `python -m ft.analysis.summarize_sampler_rl outputs/fbt_rl/nanochat/rl-sampler` |
| Tab. sampler RL, Fig. accuracy differences (reuse) | `ft/runs/reuse/ft-reuse-k3-token-runs.txt` with `ft/slurm/sampler-mismatch-ft.sbatch`, `CHECKPOINT=outputs/fbt_rl/nanochat/sft-k3` | `ft/analysis/export.py` -> `results/block5_reuse_*` |
| Control tables and figure, learning-rate rerun | see [`control/README.md`](control/README.md) | |

The notebook `paper/figures.ipynb` draws every data figure from `results/`; the method figure and the error-term
triangle are TikZ (`paper/tikz/`).

## Notes

- With TIS, SC subtracts the weighted mean score $\sum_v q_v \min(r_v, c)\,\nabla\log p_v$ (test:
  `test_truncated_is_centering_subtracts_the_weighted_mean_score`). Under PPO, the report gates SC per sampled
  token (`method.center_gate=token`); the run lists set it wherever the report uses it.
- Cluster settings (partition, account, QOS, GPU constraint) in `ft/slurm/` and `control/ctrl_1203/ctrl.sbatch`
  are those of the cluster we used.
- `ft/sampler_probe.py`, `ft/coupled_probe.py` and `ft/calibrate_nanochat.py` are diagnostics that informed the
  setup; the report does not show their numbers.
