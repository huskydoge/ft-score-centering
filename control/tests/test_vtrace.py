"""V-trace reference: targets vs an independent port of scalable_agent, MC / one-step limits,
episode-end handling, smoke runs and exact resume."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from sc_rl.config import load_plan
from sc_rl.estimators import SupportError
from sc_rl.harness import RunSpec
from sc_rl.rollouts import discounted_returns
from sc_rl.runner import run_single
from sc_rl.train_vtrace import batch_vtrace_targets, check_episode_layout, vtrace_targets
from sc_rl.utils import read_json, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-10


# ----------------------------------------------------------------------------
# Independent references
# ----------------------------------------------------------------------------


def official_from_importance_weights(log_rhos, discounts, rewards, values, bootstrap_value,
                                     clip_rho_threshold=1.0, clip_pg_rho_threshold=1.0):
    """NumPy port of deepmind/scalable_agent vtrace.from_importance_weights (time-major)."""
    rhos = np.exp(log_rhos)
    clipped_rhos = np.minimum(clip_rho_threshold, rhos) if clip_rho_threshold is not None else rhos
    cs = np.minimum(1.0, rhos)
    values_t_plus_1 = np.concatenate([values[1:], np.expand_dims(bootstrap_value, 0)], axis=0)
    deltas = clipped_rhos * (rewards + discounts * values_t_plus_1 - values)
    sequences = (discounts[::-1], cs[::-1], deltas[::-1])  # tf.reverse(axis=0)

    def scanfunc(acc, sequence_item):
        discount_t, c_t, delta_t = sequence_item
        return delta_t + discount_t * c_t * acc

    acc, scanned = np.zeros_like(bootstrap_value), []  # tf.scan with initializer zeros_like(bootstrap)
    for item in zip(*sequences):
        acc = scanfunc(acc, item)
        scanned.append(acc)
    vs_minus_v_xs = np.stack(scanned)[::-1]
    vs = vs_minus_v_xs + values
    vs_t_plus_1 = np.concatenate([vs[1:], np.expand_dims(bootstrap_value, 0)], axis=0)
    clipped_pg_rhos = np.minimum(clip_pg_rho_threshold, rhos) if clip_pg_rho_threshold is not None else rhos
    pg_advantages = clipped_pg_rhos * (rewards + discounts * vs_t_plus_1 - values)
    return vs, pg_advantages


def definition_vs(log_rhos, discounts, rewards, values, bootstrap_value, rho_bar, c_bar, lam):
    """v_s = V(x_s) + sum_{t>=s} (prod_{i=s}^{t-1} gamma_i c_i) rho_bar_t delta_t, c_i = lam min(c_bar, rho_i)."""
    rhos = np.exp(log_rhos)
    cl = rhos if rho_bar is None else np.minimum(rho_bar, rhos)
    cs = lam * (rhos if c_bar is None else np.minimum(c_bar, rhos))
    v_tp1 = np.concatenate([values, bootstrap_value[None]], axis=0)
    T = len(rewards)
    vs = []
    for s in range(T):
        v_s = np.copy(values[s])
        for t in range(s, T):
            v_s += (np.prod(discounts[s:t], axis=0) * np.prod(cs[s:t], axis=0) * cl[t]
                    * (rewards[t] + discounts[t] * v_tp1[t + 1] - values[t]))
        vs.append(v_s)
    return np.stack(vs)


def random_time_major(seed, T=17, B=6):
    rng = np.random.default_rng(seed)
    log_rhos = 1.5 * rng.standard_normal((T, B))
    discounts = np.where(rng.random((T, B)) < 0.15, 0.0, 0.97)  # zeros = episode ends inside the sequence
    rewards = rng.standard_normal((T, B))
    values = rng.standard_normal((T, B))
    bootstrap = rng.standard_normal(B)
    return log_rhos, discounts, rewards, values, bootstrap


def random_episodes(seed, B=7, H=12, gamma=0.95):
    """Batch-major complete episodes of varying length, padded; objective terminal at each last step."""
    rng = np.random.default_rng(seed)
    lengths = rng.integers(1, H + 1, size=B)
    lengths[0] = H
    valid = np.arange(H)[None, :] < lengths[:, None]
    obj = np.zeros((B, H), dtype=bool)
    obj[np.arange(B), lengths - 1] = True
    reward = np.where(valid, rng.standard_normal((B, H)), 0.0)
    values = np.where(valid, rng.standard_normal((B, H)), 0.0)
    log_rhos = np.where(valid, rng.standard_normal((B, H)), 0.0)
    return reward, valid, obj, values, log_rhos, gamma


# ----------------------------------------------------------------------------
# Pure targets
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("rho_bar,pg_rho_bar", [(1.0, 1.0), (2.0, 1.5), (0.5, 1.0), (None, None), (1.0, None)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_official_port(seed, rho_bar, pg_rho_bar):
    lr, d, r, v, bv = random_time_major(seed)
    vs_ref, pg_ref = official_from_importance_weights(lr, d, r, v, bv, rho_bar, pg_rho_bar)
    out = vtrace_targets(lr, d, r, v, bv, rho_bar=rho_bar, c_bar=1.0, lam=1.0, pg_rho_bar=pg_rho_bar)
    assert np.abs(out.vs - vs_ref).max() < TOL
    assert np.abs(out.pg_advantages - pg_ref).max() < TOL
    assert np.abs(out.vs - definition_vs(lr, d, r, v, bv, rho_bar, 1.0, 1.0)).max() < TOL
    # q_minus_v is the advantage before the pg ratio weight
    assert np.abs(out.clipped_pg_rhos * out.q_minus_v - out.pg_advantages).max() < TOL


@pytest.mark.parametrize("c_bar", [0.5, 1.0, 2.0, None])
@pytest.mark.parametrize("lam", [0.0, 0.5, 0.95, 1.0])
def test_lambda_and_c_bar_match_definition(c_bar, lam):
    lr, d, r, v, bv = random_time_major(7)
    out = vtrace_targets(lr, d, r, v, bv, rho_bar=1.5, c_bar=c_bar, lam=lam, pg_rho_bar=1.5)
    assert np.abs(out.vs - definition_vs(lr, d, r, v, bv, 1.5, c_bar, lam)).max() < TOL


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_on_policy_lambda1_equals_finite_horizon_mc(seed):
    reward, valid, obj, values, _, gamma = random_episodes(seed)
    out = batch_vtrace_targets(reward, valid, obj, values, np.zeros_like(reward), gamma, 1.0, 1.0, 1.0, 1.0)
    G = discounted_returns(reward, valid, gamma)
    assert np.abs(out.vs - G).max() < TOL                       # independent of the (arbitrary) critic
    assert np.abs(out.pg_advantages - np.where(valid, G - values, 0.0)).max() < TOL


@pytest.mark.parametrize("seed", [0, 1])
def test_lambda0_gives_one_step_targets(seed):
    reward, valid, obj, values, log_rhos, gamma = random_episodes(seed)
    out = batch_vtrace_targets(reward, valid, obj, values, log_rhos, gamma, 1.0, 1.0, 0.0, 1.0)
    v_next = np.zeros_like(values)
    v_next[:, :-1] = values[:, 1:]
    v_next = np.where(obj, 0.0, v_next)  # no bootstrap at objective terminals
    clipped = np.minimum(1.0, np.exp(log_rhos))
    one_step = values + clipped * (reward + gamma * v_next - values)
    assert np.abs(out.vs - np.where(valid, one_step, 0.0)).max() < TOL
    # on-policy one-step target r + gamma V(x')
    out1 = batch_vtrace_targets(reward, valid, obj, values, np.zeros_like(reward), gamma, 1.0, 1.0, 0.0, 1.0)
    assert np.abs(out1.vs - np.where(valid, reward + gamma * v_next, 0.0)).max() < TOL


def test_padding_and_episode_ends_do_not_leak():
    reward, valid, obj, values, log_rhos, gamma = random_episodes(5)
    base = batch_vtrace_targets(reward, valid, obj, values, log_rhos, gamma, 1.0, 1.0, 0.9, 1.0)
    junk = np.random.default_rng(9).standard_normal(reward.shape) * 100
    out = batch_vtrace_targets(np.where(valid, reward, junk), valid, obj, np.where(valid, values, junk),
                               np.where(valid, log_rhos, junk), gamma, 1.0, 1.0, 0.9, 1.0)
    for a, b in zip(base, out):
        assert np.abs(a - b).max() < TOL
        assert np.all(b[~valid] == 0.0)
    # each row equals the same episode processed alone (no cross-episode bootstrapping)
    for i in range(reward.shape[0]):
        sl = slice(i, i + 1)
        single = batch_vtrace_targets(reward[sl], valid[sl], obj[sl], values[sl], log_rhos[sl], gamma, 1.0, 1.0,
                                      0.9, 1.0)
        assert np.abs(single.vs - base.vs[sl]).max() < TOL


def test_support_and_layout_errors_are_explicit():
    lr, d, r, v, bv = random_time_major(3)
    bad = lr.copy()
    bad[2, 1] = np.inf  # behavior probability 0 for a taken action
    with pytest.raises(SupportError):
        vtrace_targets(bad, d, r, v, bv)
    bad[2, 1] = np.nan
    with pytest.raises(SupportError):
        vtrace_targets(bad, d, r, v, bv)
    ok = lr.copy()
    ok[2, 1] = -np.inf  # learner probability 0: weight 0, still finite
    out = vtrace_targets(ok, d, r, v, bv)
    assert np.isfinite(out.vs).all() and out.pg_advantages[2, 1] == 0.0
    reward, valid, obj, values, log_rhos, gamma = random_episodes(1)
    obj2 = obj.copy()
    obj2[0, -1] = False
    with pytest.raises(ValueError):
        check_episode_layout(valid, obj2)
    gap = valid.copy()
    gap[0, 3] = False
    with pytest.raises(ValueError):
        check_episode_layout(gap, obj)


# ----------------------------------------------------------------------------
# Trainer smoke and resume
# ----------------------------------------------------------------------------

STEPS_PER_ROUND = {"queue_switch": 8 * 256, "reacher": 40 * 50}


def small_plan(task: str) -> dict:
    plan = copy.deepcopy(load_plan(ROOT / "experiment_plan.yaml"))
    plan["tasks"][task]["eval"] = {"interval_steps": 2 * STEPS_PER_ROUND[task], "episodes": 4, "final_episodes": 4}
    return plan


def make_spec(task: str, lag: int, rounds: int, sc: bool, seed: int = 3) -> RunSpec:
    return RunSpec(run_id=f"test.vtrace.{task}.L{lag}.sc{int(sc)}.s{seed}", phase="test", block="vtrace", task=task,
                   method="vtrace", seed=seed, lag=lag, overrides={"sc": sc},
                   nominal_steps=rounds * STEPS_PER_ROUND[task])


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
    """Drop wall-clock fields; everything else must reproduce exactly."""
    return {k: numeric_view(x) if isinstance(x, dict) else x for k, x in rec.items()
            if "seconds" not in k and k != "peak_vram_bytes"}


@pytest.mark.parametrize("task,sc", [("queue_switch", False), ("queue_switch", True), ("reacher", False),
                                     ("reacher", True)])
def test_smoke_lag2(tmp_path, task, sc):
    spec = make_spec(task, lag=2, rounds=4, sc=sc)
    assert run_single(spec, small_plan(task), tmp_path) == "complete"
    run = tmp_path / "runs" / spec.run_id
    ms = read_jsonl(run / "metrics.jsonl")
    assert [m["learner_round"] for m in ms] == [0, 1, 2, 3]
    assert [m["realized_lag"] for m in ms] == [0, 1, 2, 2]
    assert [m["behavior_version"] for m in ms] == [0, 0, 0, 1]
    assert all(m["trainer"] == ("vtrace_sc_exploratory" if sc else "vtrace_native") for m in ms)
    for m in ms:
        assert_finite_record(m)
        assert m["batch_transitions"] == STEPS_PER_ROUND[task]
        if sc:
            assert m["correction_grad_norm"] > 0.0
        else:
            assert m["correction_grad_norm"] == 0.0
    ev = read_jsonl(run / "eval.jsonl")
    tags = [e["tag"] for e in ev]
    assert tags[0] == "step0" and tags[-2:] == ["final_batch", "final_precision"] and "interval" in tags
    # no duplicate evaluation of the last checkpoint: final_batch is the only eval at the final env step
    assert sum(e["env_steps"] == ev[-1]["env_steps"] for e in ev if e["tag"] != "final_precision") == 1
    assert "sampler" in ev[0]  # lagged sampler evaluated separately from the learner
    assert read_json(run / "manifest.json")["trainer"] == ms[0]["trainer"]
    assert (run / "checkpoints" / "final.pt").exists()


def test_smoke_variable_length_minigrid(tmp_path):
    """Early-terminating episodes (padding) flow through the trainer; lagged sampler provenance holds."""
    plan = copy.deepcopy(load_plan(ROOT / "experiment_plan.yaml"))
    task = plan["tasks"]["minigrid_doorkey"]
    task["eval"] = {"interval_steps": 10**9, "episodes": 2, "final_episodes": 2}
    max_batch = task["episodes_per_batch"] * task["horizon"]
    spec = RunSpec(run_id="test.vtrace.minigrid.L1", phase="test", block="vtrace", task="minigrid_doorkey",
                   method="vtrace", seed=0, lag=1, overrides={"sc": True}, nominal_steps=2 * max_batch)
    assert run_single(spec, plan, tmp_path) == "complete"
    ms = read_jsonl(tmp_path / "runs" / spec.run_id / "metrics.jsonl")
    assert len(ms) >= 2 and [m["realized_lag"] for m in ms[:2]] == [0, 1]
    for m in ms:
        assert_finite_record(m)
        assert 0 < m["batch_transitions"] <= max_batch


@pytest.mark.parametrize("task", ["queue_switch", "reacher"])
def test_lag0_on_policy_limits(tmp_path, task):
    """At lag 0 rho = 1 up to float32 rounding: targets ~ MC returns and the SC centre ~ 0."""
    spec = make_spec(task, lag=0, rounds=2, sc=True)
    assert run_single(spec, small_plan(task), tmp_path) == "complete"
    for m in read_jsonl(tmp_path / "runs" / spec.run_id / "metrics.jsonl"):
        assert m["realized_lag"] == 0
        assert m["vs_mc_abs_diff_mean"] < 1e-3 * abs(m["vs_mean"])
        assert m["correction_grad_norm"] < 1e-5 * m["main_grad_norm"]


@pytest.mark.parametrize("task,sc", [("queue_switch", False), ("reacher", True)])
def test_resume_equivalence(tmp_path, task, sc):
    plan = small_plan(task)
    spec = make_spec(task, lag=2, rounds=5, sc=sc)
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
