"""Executor: pairs admitted atomically, censoring per group, resume-aware block accounting."""

from __future__ import annotations

import copy
import subprocess
import sys

import pytest

from sc_rl.followup import schedule as S
from sc_rl.followup.config import load_matrix
from sc_rl.utils import read_json, write_json


class _Done:
    def poll(self):
        return 0

    def terminate(self):
        pass


@pytest.fixture
def env(tmp_path, monkeypatch):
    M = copy.deepcopy(load_matrix())
    launched = []

    def fake_launch(run, results, configs_dir, extra):
        d = results / "runs" / run.spec.run_id
        (d / "resources").mkdir(parents=True, exist_ok=True)
        write_json(d / "manifest.json", {"run": run.spec.to_dict(), "config": {"nominal_steps": run.nominal}})
        write_json(d / "resources" / "session_x.json", {"train_transitions": run.nominal + 10, "eval_transitions": 5,
                                                         "wall_seconds": 1.0, "cpu_seconds": 1.0,
                                                         "gpu_reserved_seconds": 0.0, "eval_seconds": 0.0,
                                                         "diag_seconds": 0.0, "peak_vram_bytes": 0})
        write_json(d / "status.json", {"state": "complete"})
        launched.append(run.spec.run_id)
        return _Done()

    monkeypatch.setattr(S, "launch", fake_launch)
    return M, tmp_path, launched


def pair(M, seed, nominal=1000):
    return [S.plan_run(M, {}, "main", "main", "lunar", m, seed, 4, 0, nominal=nominal) for m in ("tis_gae", "tis_gae_sc")]


def test_pairs_never_split_by_budget(env):
    M, tmp, launched = env
    M["budget"]["blocks"]["main"] = 3000          # room for 1.5 pairs of 1000-step runs
    M["budget"]["blocks"]["reserve"] = 10**9
    runs = pair(M, 200) + pair(M, 201)
    for r in runs:
        r.max_batch, r.worst_eval = 0, 0
    out = S.execute(runs, M, tmp, tmp, poll=0.0, log=lambda *_: None)
    assert launched == [r.spec.run_id for r in runs[:2]]                # first pair complete
    assert sorted(out["budget_censored"]) == sorted(r.spec.run_id for r in runs[2:])  # second pair censored together
    for r in runs[2:]:
        assert read_json(tmp / "runs" / r.spec.run_id / "status.json")["state"] == "budget_censored"


def test_resumed_run_charged_only_remaining(env):
    M, tmp, _ = env
    r = pair(M, 202)[0]
    r.max_batch, r.worst_eval = 0, 0
    d = tmp / "runs" / r.spec.run_id
    (d / "resources").mkdir(parents=True)
    write_json(d / "manifest.json", {"run": r.spec.to_dict(), "config": {"nominal_steps": r.nominal}})
    write_json(d / "resources" / "session_a.json", {"train_transitions": 900, "eval_transitions": 0,
                                                     "wall_seconds": 1.0, "cpu_seconds": 1.0,
                                                     "gpu_reserved_seconds": 0.0, "eval_seconds": 0.0,
                                                     "diag_seconds": 0.0, "peak_vram_bytes": 0})
    M["budget"]["blocks"]["main"] = 1000
    M["budget"]["blocks"]["reserve"] = 10**9
    assert S.check_budget(M, tmp, r, []) is None                        # 900 used + 100 remaining fits exactly
    M["budget"]["blocks"]["main"] = 950
    assert S.check_budget(M, tmp, r, []) is not None
