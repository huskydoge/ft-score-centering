<h1 align="center">Drift, Reweighting, or Score Error?<br/>Diagnosing Policy-Gradient Corrections for Feedback Transformers</h1>
<p align="center">
  <p align="center">
    <a href="https://huskydoge.github.io/">Benhao Huang*</a>
    ·
    Tianjie Zhang*
    ·
    Zhiyun Zhang*
    <br/>
    *Equal contribution · Carnegie Mellon University · CMU 10-703 Deep RL, Fall 2026
  </p>
  <h3 align="center"><a href="docs/static/paper.pdf">Paper</a> | <a href="https://huskydoge.github.io/ft-score-centering/">Project page</a> | <a href="https://huggingface.co/huskydoge/fbt-sft-ckpts">Models</a> | <a href="docs/reproduce.md">Reproducing the report</a></h3>
</p>

Welcome to the codebase for our course project on RL with a Feedback Transformer (FT). Exact FT likelihoods need one
forward pass per token, so training scores responses with $K$ parallel passes or replayed sampler states. We split
the resulting policy-gradient error into drift, reweighting and score error, and test which correction removes which
part: score centering (SC), truncated importance sampling (TIS), a larger $K$, and hidden-state replay. This
repository contains the FT experiments on a nanochat d20 model and the neural-control experiments (Hopper,
LunarLander) that isolate SC.

Contents:
- [Environment Setup](#environment)
- [Model Checkpoint Download](#model-checkpoints)
- [RL Commands](#rl-commands)
- [Control Experiments](#control-experiments)
- [Code Walkthrough](#code-walkthrough)
- [Citation](#citation)

# Setup

## Environment

The FT code uses [uv](https://docs.astral.sh/uv/) and Python 3.10 to 3.12. Tests run on CPU in about a minute:

```bash
uv sync --locked
uv run pytest
```

W&B logging is off by default; add `--extra wandb` and set `wandb.mode=online` to turn it on.

## Model Checkpoints

Download the public nanochat d20 checkpoint `nanochat-students/mid-d20` to `outputs/fbt_rl/hf/mid-d20`, then our
fine-tuned FTs (`sft-k3`, `sft-k3-cont`):

```bash
huggingface-cli download huskydoge/fbt-sft-ckpts --local-dir outputs/fbt_rl/nanochat
```

To train them yourself instead, see [docs/reproduce.md](docs/reproduce.md#checkpoints).

# RL Commands

Please see [docs/reproduce.md](docs/reproduce.md) for the run list and analysis script behind every figure and
table. For example, one GRPO run with a $K{=}1$ trainer, SC and TIS:

```bash
uv run python -m ft.rl_nanochat --config ft/configs/rl-nanochat.yaml \
  checkpoint=outputs/fbt_rl/nanochat/sft-k3-cont output_dir=outputs/demo \
  method.likelihood=kpass method.passes=1 method.center=true method.tis=2.0
```

A whole study runs from its run list, one run per GPU:

```bash
bash ft/run_list.sh ft/runs/final/b3-weight-offset.txt outputs/fbt_rl/nanochat/ft-final
```

# Control Experiments

The control code has its own environment. Please see [control/README.md](control/README.md) for full commands.
For example, a short Hopper and LunarLander run with SC:

```bash
cd control && python ctrl_1203/run_ctrl.py smoke
```

# Code Walkthrough

| Path | Contents |
|---|---|
| [`ft/`](ft) | FT model, SFT, RL with every correction, configs, run lists, analysis |
| [`control/`](control) | Neural-control experiments |
| [`paper/figures.ipynb`](paper/figures.ipynb) | Notebook that draws every figure of the report |
| [`results/`](results) | Result tables (CSV) behind the figures |

The options of `ft.rl_nanochat` are documented at the top of [`ft/rl_nanochat.py`](ft/rl_nanochat.py).

# Citation

If you find our work helpful, please cite it using the following BibTeX:

```bibtex
@misc{huang2026drift,
  title  = {Drift, Reweighting, or Score Error? Diagnosing Policy-Gradient Corrections for Feedback Transformers},
  author = {Huang, Benhao and Zhang, Tianjie and Zhang, Zhiyun},
  year   = {2026},
  note   = {CMU 10-703 course project}
}
```

# Acknowledgement

The FT is built on [nanochat](https://github.com/karpathy/nanochat), trained on
[Reasoning Gym](https://github.com/open-thought/reasoning-gym) `chain_sum`.
