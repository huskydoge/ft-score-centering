"""Native PPO reference: clipped-surrogate gating, value clipping, GAE limits, smoke runs and exact resume."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from sc_rl.config import load_plan
from sc_rl.harness import RunSpec
from sc_rl.rollouts import discounted_returns
from sc_rl.runner import run_single
from sc_rl.train_ppo import PPOTrainer, clipped_surrogate_loss, gae_advantages, ppo_value_loss
from sc_rl.utils import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-10


# ----------------------------------------------------------------------------
# Pure pieces
# ----------------------------------------------------------------------------


def test_clipped_surrogate_gradient_gating():
    eps = 0.2
    ratio = torch.tensor([1.5, 0.5, 1.5, 0.5, 1.1, 0.9, 1.1, 0.9, 1.0], dtype=torch.float64)
    sign = torch.tensor([1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0], dtype=torch.float64)
    adv = sign * torch.linspace(0.3, 2.0, 9, dtype=torch.float64)
    old_logp = torch.randn(9, dtype=torch.float64, generator=torch.Generator().manual_seed(0)).requires_grad_()
    new_logp = (old_logp.detach() + ratio.log()).requires_grad_()
    loss = clipped_surrogate_loss(new_logp, old_logp, adv, eps).sum()
    g_new, g_old = torch.autograd.grad(loss, [new_logp, old_logp], allow_unused=True)
    assert g_old is None  # old log-probs are detached
    # ratio > 1+eps with A > 0, and ratio < 1-eps with A < 0: clipped branch, exactly zero gradient
    assert torch.all(g_new[:2] == 0.0)
    # otherwise the unclipped branch is active: d/dlogp (-A ratio) = -A ratio
    assert torch.all(g_new[2:] != 0.0)
    assert torch.abs(g_new[2:] - (-adv * ratio)[2:]).max() < 1e-12


def test_value_loss_clipping_uses_the_pessimistic_branch():
    old_v = torch.zeros(2, dtype=torch.float64)
    ret = torch.ones(2, dtype=torch.float64)
    new_v = torch.tensor([-0.5, 1.5], dtype=torch.float64, requires_grad=True)
    loss = ppo_value_loss(new_v, old_v, ret, clip=0.2, clip_vloss=True)
    expect = 0.5 * (max(1.5**2, 1.2**2) + max(0.5**2, 0.8**2)) / 2
    assert abs(float(loss.detach()) - expect) < TOL
    (g,) = torch.autograd.grad(loss, new_v)
    assert g[0] != 0.0 and g[1] == 0.0  # second sample: the clipped (constant) error dominates
    plain = ppo_value_loss(new_v, old_v, ret, clip=0.2, clip_vloss=False)
    assert abs(float(plain.detach()) - 0.5 * (1.5**2 + 0.5**2) / 2) < TOL


def random_episodes(seed, B=6, H=11, gamma=0.97):
    rng = np.random.default_rng(seed)
    lengths = rng.integers(1, H + 1, size=B)
    lengths[0] = H
    valid = np.arange(H)[None, :] < lengths[:, None]
    obj = np.zeros((B, H), dtype=bool)
    obj[np.arange(B), lengths - 1] = True
    reward = np.where(valid, rng.standard_normal((B, H)), 0.0)
    value = np.where(valid, rng.standard_normal((B, H)), 0.0)
    return reward, value, valid, obj, gamma


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gae_lambda1_no_bootstrap_equals_mc_minus_value(seed):
    reward, value, valid, obj, gamma = random_episodes(seed)
    adv, ret = gae_advantages(reward, value, valid, obj, gamma, 1.0)
    G = discounted_returns(reward, valid, gamma)
    assert np.abs(adv - np.where(valid, G - value, 0.0)).max() < TOL
    assert np.abs(ret - G).max() < TOL


def cleanrl_gae(rewards, values, dones, next_value, next_done, gamma, gae_lambda):
    """CleanRL ppo.py GAE loop for one env stream (dones[t]: obs t starts a new episode)."""
    num_steps = len(rewards)
    advantages = np.zeros_like(rewards)
    lastgaelam = 0.0
    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            nextnonterminal = 1.0 - next_done
            nextvalues = next_value
        else:
            nextnonterminal = 1.0 - dones[t + 1]
            nextvalues = values[t + 1]
        delta = rewards[t] + gamma * nextvalues * nextnonterminal - values[t]
        advantages[t] = lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
    return advantages, advantages + values


@pytest.mark.parametrize("lam", [0.0, 0.95, 1.0])
def test_gae_matches_cleanrl_on_concatenated_episodes(lam):
    reward, value, valid, obj, gamma = random_episodes(4)
    adv, ret = gae_advantages(reward, value, valid, obj, gamma, lam)
    r, v = reward[valid], value[valid]                # row-major: episodes back to back
    dones = np.zeros(len(r))
    starts = np.cumsum(valid.sum(1))[:-1]
    dones[starts] = 1.0
    a_ref, ret_ref = cleanrl_gae(r, v, dones, next_value=123.0, next_done=1.0, gamma=gamma, gae_lambda=lam)
    assert np.abs(adv[valid] - a_ref).max() < TOL
    assert np.abs(ret[valid] - ret_ref).max() < TOL


# ----------------------------------------------------------------------------
# Trainer
# ----------------------------------------------------------------------------

STEPS_PER_ROUND = {"queue_switch": 8 * 256, "reacher": 40 * 50}


def small_plan(task: str) -> dict:
    plan = copy.deepcopy(load_plan(ROOT / "experiment_plan.yaml"))
    plan["tasks"][task]["eval"] = {"interval_steps": 2 * STEPS_PER_ROUND[task], "episodes": 4, "final_episodes": 4}
    return plan


def make_spec(task: str, rounds: int, lag: int = 0, overrides: dict | None = None, seed: int = 5) -> RunSpec:
    return RunSpec(run_id=f"test.ppo.{task}.L{lag}.s{seed}", phase="test", block="ppo", task=task, method="ppo",
                   seed=seed, lag=lag, overrides=overrides or {}, nominal_steps=rounds * STEPS_PER_ROUND[task])


def assert_finite_record(rec, path=""):
    for k, x in rec.items():
        if isinstance(x, dict):
            assert_finite_record(x, f"{path}{k}.")
        elif isinstance(x, bool) or x is None:
            continue
        elif isinstance(x, (int, float)):
            assert math.isfinite(x), f"{path}{k} = {x}"
        elif isinstance(x, str):
            assert x not in ("nan", "inf", "-inf"), f"{path}{k} = {x}"


def numeric_view(rec):
    return {k: numeric_view(x) if isinstance(x, dict) else x for k, x in rec.items()
            if "seconds" not in k and k != "peak_vram_bytes"}


def test_rejects_stale_distorted_or_sc(tmp_path):
    plan = small_plan("queue_switch")
    with pytest.raises(ValueError, match="lag must be 0"):
        PPOTrainer(make_spec("queue_switch", 2, lag=2), plan, tmp_path)
    spec = make_spec("queue_switch", 2)
    spec.distortion_kl = 0.01
    with pytest.raises(ValueError, match="distortion"):
        PPOTrainer(spec, plan, tmp_path)
    with pytest.raises(ValueError, match="PPO\\+SC"):
        PPOTrainer(make_spec("queue_switch", 2, overrides={"sc": True}), plan, tmp_path)


@pytest.mark.parametrize("task", ["queue_switch", "reacher"])
def test_smoke(tmp_path, task):
    rounds = 3
    plan = small_plan(task)
    spec = make_spec(task, rounds)
    assert run_single(spec, plan, tmp_path) == "complete"
    run = tmp_path / "runs" / spec.run_id
    ms = read_jsonl(run / "metrics.jsonl")
    cfg = plan["methods"]["ppo"][task]
    assert [m["learner_round"] for m in ms] == list(range(rounds))
    for k, m in enumerate(ms):
        assert_finite_record(m)
        assert m["trainer"] == "ppo_native" and m["realized_lag"] == 0 and m["behavior_version"] == k
        assert m["n_updates"] == cfg["epochs"] * cfg["minibatches"]
        assert abs(m["lr"] - cfg["lr"] * (1.0 - k / rounds)) < 1e-15  # CleanRL linear annealing
        assert m["pre_ratio_max_abs_dev"] < 1e-5   # sampled from the current learner (float32 rounding only)
        assert abs(m["kl_q_p_mean"]) < 1e-6
        assert m["step_kl"] > 0.0 and m["approx_kl"] >= 0.0
        assert 0.0 <= m["clipfrac"] <= 1.0
    ev = read_jsonl(run / "eval.jsonl")
    assert [e["tag"] for e in ev] == ["step0", "interval", "final_batch", "final_precision"]
    assert all("sampler" not in e for e in ev)  # sampler == learner


def test_smoke_variable_length_minigrid(tmp_path):
    """Early-terminating episodes (padding) flow through GAE and the minibatch loop; step-based annealing."""
    plan = copy.deepcopy(load_plan(ROOT / "experiment_plan.yaml"))
    task = plan["tasks"]["minigrid_doorkey"]
    task["eval"] = {"interval_steps": 10**9, "episodes": 2, "final_episodes": 2}
    max_batch = task["episodes_per_batch"] * task["horizon"]
    spec = RunSpec(run_id="test.ppo.minigrid.L0", phase="test", block="ppo", task="minigrid_doorkey", method="ppo",
                   seed=0, nominal_steps=2 * max_batch)
    assert run_single(spec, plan, tmp_path) == "complete"
    ms = read_jsonl(tmp_path / "runs" / spec.run_id / "metrics.jsonl")
    lr0 = plan["methods"]["ppo"]["minigrid_doorkey"]["lr"]
    steps_before = [m["env_steps"] - m["batch_transitions"] for m in ms]
    for m, s0 in zip(ms, steps_before):
        assert_finite_record(m)
        assert 0 < m["batch_transitions"] <= max_batch
        assert abs(m["lr"] - lr0 * (1.0 - s0 / spec.nominal_steps)) < 1e-15


@pytest.mark.parametrize("task,overrides", [("queue_switch", {}), ("reacher", {"epochs": 2, "minibatches": 8})])
def test_resume_equivalence(tmp_path, task, overrides):
    plan = small_plan(task)
    spec = make_spec(task, rounds=5, overrides=overrides)
    assert run_single(spec, plan, tmp_path / "full") == "complete"
    assert run_single(spec, plan, tmp_path / "split", stop_after_rounds=2) == "interrupted"
    assert run_single(spec, plan, tmp_path / "split") == "complete"
    a, b = tmp_path / "full" / "runs" / spec.run_id, tmp_path / "split" / "runs" / spec.run_id
    ma, mb = read_jsonl(a / "metrics.jsonl"), read_jsonl(b / "metrics.jsonl")
    assert len(ma) == len(mb) == 5
    assert [numeric_view(r) for r in ma] == [numeric_view(r) for r in mb]
    assert read_jsonl(a / "eval.jsonl") == read_jsonl(b / "eval.jsonl")
    ca = torch.load(a / "checkpoints" / "final.pt", weights_only=False)
    cb = torch.load(b / "checkpoints" / "final.pt", weights_only=False)
    for key in ("actor", "critic"):
        for name, t in ca[key].items():
            assert torch.equal(t, cb[key][name]), f"{key}.{name}"
    assert ca["rng"] == cb["rng"]
