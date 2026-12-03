"""Simulator-clone diagnostic: the V-trace coefficient path equals the trainer's coefficient on recorded data."""

from __future__ import annotations

import numpy as np
import torch

from sc_rl.estimators import gaussian_logprob
from sc_rl.followup.config import FURunSpec, load_matrix
from sc_rl.followup.core import features
from sc_rl.followup.diagnose import DTYPE, load_diag, vtrace_prefix_coefficient
from sc_rl.followup.trainer import FollowupTrainer


def test_vtrace_prefix_coefficient_matches_trainer_on_recorded_suffixes(tmp_path):
    M = load_matrix()
    cal = {"transitions": 1500, "max_epochs": 3, "val_frac": 0.2, "sigma_floor": 0.01, "target": "mc_return"}
    ov = {"actor_lr": 1e-3, "calibration": cal, "batch_target_transitions": 1024,
          "eval": {"episodes": 2, "final_episodes": 2, "det_final_episodes": 1}}
    tr = FollowupTrainer(FURunSpec("v", "test", "test", "hopper", "vtrace", 0, 2, 9000, ov), M, tmp_path)
    assert tr.run() == "complete"
    d = load_diag(tmp_path / "runs" / "v", "diag_050")
    cfg, st, b = d["cfg"], d["state"], d["batch"]
    order = np.argsort(b["t"], kind="stable")
    for i in order[np.linspace(0, len(order) - 1, 6).astype(int)]:
        k, t0 = int(b["episode_row"][i]), int(b["t"][i])
        idx = np.nonzero(b["episode_row"] == k)[0]
        idx = idx[np.argsort(b["t"][idx])]
        idx = idx[b["t"][idx] >= t0]
        R, Vs, lr = [], [], []
        with torch.no_grad():
            for j in idx:
                x = torch.as_tensor(features(st["norm"], b["raw_obs"][j][None], np.array([b["ttg"][j]])), dtype=DTYPE)
                Vs.append(float(d["critic"](x)))
                mu, ls = d["actor"](x)
                lr.append(float(gaussian_logprob(torch.as_tensor(b["latent"][j][None], dtype=DTYPE), mu, ls))
                          - float(b["behavior_logp"][j]))
                R.append(float(b["reward"][k, int(b["t"][j])]))
        c = vtrace_prefix_coefficient(R, Vs, lr, cfg)
        assert abs(c - d["A_used"][i]) < 1e-9
        lr2 = list(lr)
        lr2[0] += 3.0                                   # the prefix action's own ratio never enters the coefficient
        assert vtrace_prefix_coefficient(R, Vs, lr2, cfg) == c
