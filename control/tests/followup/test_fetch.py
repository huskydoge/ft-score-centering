"""Supplementary FetchReach-v4 adapter (2026-11-02): native task semantics, success rate, trainer smoke run."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

from sc_rl.followup.config import TASK_INDEX, FURunSpec, load_matrix, resolve_config
from sc_rl.followup.core import SlotEnvs, _episode_outcome
from sc_rl.followup.trainer import FollowupTrainer
from sc_rl.utils import read_jsonl

ENV_ID = "sc_rl.followup.fetch_env:FetchReachFlat-v4"
pytestmark = pytest.mark.skipif("fetch" not in TASK_INDEX, reason="FetchReach support (hashed-code patch) not applied")
SUPP = "configs/followup/supp/experiment_matrix.yaml"


@pytest.fixture(scope="module")
def M():
    from sc_rl.followup.config import ROOT

    return load_matrix(ROOT / SUPP)


def test_flat_fetch_reach_keeps_native_reward_horizon_and_success():
    env = gym.make(ENV_ID, disable_env_checker=True, max_episode_steps=50)
    assert env.observation_space.shape == (16,) and env.action_space.shape == (4,)
    o, _ = env.reset(seed=3)
    rng = np.random.default_rng(0)
    rewards = []
    for t in range(60):
        o, r, term, trunc, info = env.step(rng.uniform(-1, 1, 4))
        rewards.append(r)
        assert not term                                         # reaching the goal never ends the episode
        assert "is_success" in info
        if trunc:
            break
    assert t + 1 == 50 and set(rewards) <= {-1.0, 0.0}
    longer = gym.make(ENV_ID, disable_env_checker=True, max_episode_steps=70)   # no hidden inner time limit
    longer.reset(seed=3)
    assert not any(longer.step(np.zeros(4))[3] for _ in range(60))
    assert (rewards[-1] == 0.0) == bool(info["is_success"])    # both use the achieved goal after the step


def test_flat_observation_order_and_determinism():
    from sc_rl.followup import fetch_env

    fetch_env._patch()                                         # the raw upstream env needs the shim too
    raw = gym.make("gymnasium_robotics:FetchReach-v4", disable_env_checker=True)
    flat = gym.make(ENV_ID, disable_env_checker=True)
    d, _ = raw.reset(seed=5)
    f, _ = flat.reset(seed=5)
    np.testing.assert_array_equal(f, np.concatenate([d["achieved_goal"], d["desired_goal"], d["observation"]]))
    a = np.full(4, 0.3)
    np.testing.assert_array_equal(flat.step(a)[0], gym.wrappers.FlattenObservation(raw).observation(raw.step(a)[0]))


def test_slot_env_and_episode_outcome_report_success():
    env = SlotEnvs(ENV_ID, 2, 50)
    assert env.raw_dim == 16 and env.action_kind == "continuous" and env.act_dim == 4
    ep = {"n": 50, "rew": [-1.0] * 49 + [0.0], "term": False, "trunc": True}
    assert _episode_outcome(ENV_ID, ep, {"is_success": 1.0}, {})["success"] is True
    assert _episode_outcome(ENV_ID, ep, {"is_success": 0.0}, {})["success"] is False
    assert "success" not in _episode_outcome("Hopper-v5", ep, {"x_position": 1.0}, {"x_position": 0.0})


def test_fetch_configs_resolve_without_other_tasks_ppo_blocks(M):
    c = resolve_config(M, FURunSpec("x", "fresh_gate", "fresh_gate", "fetch", "ppo", 100))
    assert c["lr"] == 3.0e-4 and c["horizon"] == 50 and c["env_id"] == ENV_ID
    assert not {"lunar", "hopper", "swimmer", "fetch"} & set(c)
    s = resolve_config(M, FURunSpec("y", "fresh_gate", "fresh_gate", "swimmer", "ppo", 100))
    assert not {"lunar", "hopper", "swimmer", "fetch"} & set(s)
    assert c["eval_env_seeds"][0] != s["eval_env_seeds"][0]     # distinct per-task eval seed bases


def test_fetch_tis_sc_trainer_smoke_records_success(M, tmp_path):
    cal = {"transitions": 1000, "max_epochs": 2, "val_frac": 0.2, "sigma_floor": 0.01, "target": "mc_return"}
    ov = {"actor_lr": 1e-3, "calibration": cal, "batch_target_transitions": 512, "aux_k": 16,
          "eval": {"episodes": 2, "final_episodes": 3, "det_final_episodes": 1}}
    tr = FollowupTrainer(FURunSpec("t.fetch", "test", "test", "fetch", "tis_gae_sc", 0, 2, 4000, ov), M, tmp_path)
    assert tr.run() == "complete"
    ev = read_jsonl(tmp_path / "runs" / "t.fetch" / "eval.jsonl")
    fin = [e for e in ev if e["tag"] == "final"][-1]["learner"]
    assert 0.0 <= fin["success_rate"] <= 1.0 and fin["mean_length"] == 50
