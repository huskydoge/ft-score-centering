"""Regression tests for review findings: seeds, endpoints, evidence labels, frozen hashes, versions, locks."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import torch

from sc_rl.analysis import auc, evidence_statement, paired_effect, run_summary, load_run
from sc_rl.config import apply_resolutions, plan_hash
from sc_rl.estimators import SupportError
from sc_rl.harness import RunSpec, resolve_run_config
from sc_rl.policies import CategoricalActor
from sc_rl.rollouts import calibrate_categorical_distortion
from sc_rl.runner import frozen_mismatch
from sc_rl.scheduler import ExecutorLock, plan_phase_runs
from sc_rl.utils import sha256_obj, write_json


def _spec(phase, seed, task="queue_switch", method="tis", lag=16):
    return RunSpec(run_id=f"{phase}.x.{task}.{method}.s{seed}", phase=phase, block="x", task=task, method=method,
                   seed=seed, lag=lag)


@pytest.mark.parametrize("task", ["queue_switch", "reacher", "minigrid_doorkey"])
def test_pilot_eval_seeds_are_disjoint_from_confirmatory(base_plan, task):
    pilot = resolve_run_config(base_plan, _spec("pilot", 0, task))
    core = resolve_run_config(base_plan, _spec("core", 100, task))
    p_all = set(pilot["eval_env_seeds"]) | set(pilot["final_eval_env_seeds"])
    c_all = set(core["eval_env_seeds"]) | set(core["final_eval_env_seeds"])
    assert not p_all & c_all
    # confirmatory runs of different phases / seeds share the same (paired) evaluation seeds
    dist = resolve_run_config(base_plan, _spec("distortion", 101, task))
    assert dist["eval_env_seeds"] == core["eval_env_seeds"]


def test_variable_length_endpoint_is_reachable(base_plan):
    plan = apply_resolutions(base_plan, {"high_lag": {"queue_switch": 16, "reacher": 16, "minigrid_doorkey": 16}})
    runs = plan_phase_runs(plan, "transfer")
    t = plan["tasks"]["minigrid_doorkey"]
    batch = t["episodes_per_batch"] * t["horizon"]
    for r in runs:
        assert r.auc_endpoint == t["nominal_steps"] - batch
    # any final step count allowed by the stopping rule (>= nominal - batch + 1) reaches the endpoint
    x = np.array([0.0, 400_000.0, t["nominal_steps"] - batch + 1.0])
    assert np.isfinite(auc(x, np.array([0.0, 0.5, 0.7]), r.auc_endpoint))
    for r in plan_phase_runs(plan, "core"):
        assert r.auc_endpoint == r.nominal_steps


def test_minigrid_complete_run_has_finite_auc(plan, tmp_path):
    from sc_rl.train_mc import MCTrainer

    t = plan["tasks"]["minigrid_doorkey"]
    batch = t["episodes_per_batch"] * t["horizon"]
    plan["tasks"]["minigrid_doorkey"]["episodes_per_batch"] = 2
    batch = 2 * t["horizon"]
    spec = RunSpec(run_id="mg", phase="pilot", block="x", task="minigrid_doorkey", method="tis", seed=0, lag=1,
                   nominal_steps=2 * batch + 100)
    tr = MCTrainer(spec, plan, tmp_path)
    assert tr.run() == "complete"
    s = run_summary(load_run(tmp_path / "runs" / "mg"), tr.cfg["auc_endpoint"])
    assert np.isfinite(s["disc_auc"])


def test_harmful_effect_is_not_labelled_as_improvement():
    a = {s: 0.0 for s in range(10)}
    b = {s: 1.0 + 0.01 * s for s in range(10)}
    e = paired_effect(a, b, threshold=0.1, n_boot=2000)
    assert e["direction"] == "harm" and e["harm_ci_excludes_zero"] and not e["improvement_ci_excludes_zero"]
    assert not e["improvement_point_ge_threshold"] and e["harm_point_ge_threshold"]
    txt = evidence_statement(e)
    assert txt.startswith("有害") and "改善" not in txt
    # a non-positive threshold (failed anchor) yields no threshold claims
    e2 = paired_effect(b, a, threshold=-0.05, n_boot=2000)
    assert "threshold" not in e2 and "threshold_note" in e2


def test_sign_flip_minimum_p_for_five_pairs():
    e = paired_effect({s: 1.0 + s for s in range(5)}, {s: 0.0 for s in range(5)}, threshold=None, n_boot=500)
    assert e["sign_flip_p"] == pytest.approx(0.0625)


def test_runner_refuses_when_frozen_config_changed(base_plan, tmp_path):
    plan = apply_resolutions(base_plan, {"learner_device": "cpu", "high_lag": {"queue_switch": 16, "reacher": 16}})
    runs = plan_phase_runs(plan, "core")
    r = runs[0]
    write_json(tmp_path / "run_manifest.json", {"runs": [r.to_dict()]})
    extra = {"plan_hash": plan_hash(plan)}
    assert frozen_mismatch(plan, r.spec, extra, tmp_path) is None
    changed = copy.deepcopy(plan)
    changed["defaults"]["tis_cap"] = 3.0
    assert "plan" in frozen_mismatch(changed, r.spec, extra, tmp_path)
    # plan hash recomputed for the changed plan but manifest config hash still frozen -> refused
    assert "config hash" in frozen_mismatch(changed, r.spec, {"plan_hash": plan_hash(changed)}, tmp_path)
    assert frozen_mismatch(plan, runs[1].spec, extra, tmp_path) == "run id not present in any frozen run manifest"
    assert frozen_mismatch(plan, r.spec, None, tmp_path) is None  # pilot runs carry no frozen hash


def test_resume_refuses_across_training_code_versions(make_trainer, plan, tmp_path, monkeypatch):
    tr = make_trainer(plan, tmp_path, "queue_switch", "pg", rounds=3)
    assert tr.run(stop_after_rounds=1) == "interrupted"
    import sc_rl.harness as harness

    real = harness.version_info
    monkeypatch.setattr(harness, "version_info", lambda: {**real(), "code_hash": "different"})
    tr2 = make_trainer(plan, tmp_path, "queue_switch", "pg", rounds=3)
    with pytest.raises(RuntimeError, match="training code changed"):
        tr2.run()
    st = json.loads((tr2.run_dir / "status.json").read_text())
    assert st["state"] == "error"


def test_unreachable_distortion_target_raises():
    torch.manual_seed(0)
    actor = CategoricalActor(4, 3, [8])
    with torch.no_grad():
        actor.net[-1].bias.copy_(torch.tensor([6.0, 0.0, 0.0]))  # p(a0) ~ 0.995 everywhere
    probe = np.zeros((16, 4), dtype=np.float32)
    d = np.array([1.0, -0.5, -0.5])  # pushes mass further onto a0: KL bounded by -log p(a0) ~ 0.005
    with pytest.raises(SupportError, match="unreachable"):
        calibrate_categorical_distortion(actor, actor.state_dict(), probe, d / np.linalg.norm(d), 0.1)
    alpha = calibrate_categorical_distortion(actor, actor.state_dict(), probe, -d / np.linalg.norm(d), 0.1)
    assert alpha > 0


def test_executor_lock_is_exclusive(tmp_path):
    with ExecutorLock(tmp_path):
        with pytest.raises(RuntimeError, match="another executor"):
            with ExecutorLock(tmp_path):
                pass
    with ExecutorLock(tmp_path):  # released after exit
        pass


def test_manifest_config_hash_matches_resolved_config(base_plan):
    plan = apply_resolutions(base_plan, {"learner_device": "cpu", "high_lag": {"queue_switch": 32, "reacher": 16},
                                         "task_overrides": {"queue_switch": {"actor_lr": 1e-3}}})
    for r in plan_phase_runs(plan, "core")[:6]:
        assert r.config_hash == sha256_obj(resolve_run_config(plan, r.spec))
        if r.spec.task == "queue_switch" and plan["methods"][r.spec.method]["trainer"] == "mc":
            assert resolve_run_config(plan, r.spec)["actor_lr"] == 1e-3


def test_critic_bias_init_option_only_changes_first_baseline(make_trainer, plan, tmp_path):
    from conftest import manual_round, start_manual

    a = make_trainer(plan, tmp_path / "a", "reacher", "tis", rounds=2)
    b = make_trainer(plan, tmp_path / "b", "reacher", "tis", rounds=2, overrides={"critic_bias_init": "first_batch_mean"})
    for tr in (a, b):
        start_manual(tr)
    ma, mb = manual_round(a), manual_round(b)
    # identical data (same RNG streams), different baseline residual at round 0
    assert ma["batch_disc_return"] == mb["batch_disc_return"]
    assert abs(mb["adv_mean"]) < 1e-4 < abs(ma["adv_mean"])
