"""Next-phase trainer option `baseline` (configs/next_phase/DESIGN.md section 2, critic level Z).

baseline 'constant' (tis_gae only) feeds V(s) := critic.mu0 to GAE, so at gae_lambda = 1 the actor's raw advantage is
A_raw = G_t - mu0 (MC return-to-go minus the calibrated constant) and A_used its batch normalisation; the critic is
still calibrated and fitted (on the lambda-return = G_t) but never reaches the actor.  The default (key absent or
'critic') must reproduce the follow-up trainer exactly, and the offline diagnostics must recompute the same A_used.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sc_rl.followup import diagnose as D
from sc_rl.followup.config import ROOT, FURunSpec, load_matrix
from sc_rl.followup.trainer import FollowupTrainer
from sc_rl.rollouts import discounted_returns
from sc_rl.train_ppo import gae_advantages
from sc_rl.utils import read_jsonl

from .test_ac import TIMING, make, small_spec

Z = {"baseline": "constant", "gae_lambda": 1.0}


@pytest.fixture(scope="module")
def M():
    return load_matrix()


def _rounds(tr, n):
    out = []
    for _ in range(n):
        out.append({k: v for k, v in tr.train_round().items() if k not in TIMING})
        tr.round += 1
    return out


def _state(tr):
    return {**{f"a.{k}": v for k, v in tr.actor.state_dict().items()},
            **{f"c.{k}": v for k, v in tr.critic.state_dict().items()}}


def test_default_baseline_is_critic_and_bit_identical(M, tmp_path):
    """Key absent (every follow-up config) == baseline 'critic': same metrics and parameters, round by round."""
    a = make(M, tmp_path / "a", "lunar", "tis_gae_sc", lag=2, seed=3, run_id="b")
    b = make(M, tmp_path / "b", "lunar", "tis_gae_sc", lag=2, seed=3, run_id="b", baseline="critic")
    assert "baseline" not in a.cfg and b.cfg["baseline"] == "critic"
    assert a.baseline == b.baseline == "critic"
    ia, ib = a.calibrate(), b.calibrate()
    for k in ("critic_hash", "actor_hash", "norm_hash", "mu0", "sigma0", "best_epoch", "val_mse_norm_by_epoch"):
        assert ia[k] == ib[k], k
    ma, mb = _rounds(a, 3), _rounds(b, 3)
    assert ma == mb
    sa, sb = _state(a), _state(b)
    assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


@pytest.mark.parametrize("task", ["lunar", "hopper"])
def test_constant_baseline_uses_mc_return_minus_mu0(M, tmp_path, monkeypatch, task):
    tr = make(M, tmp_path, task, "tis_gae_sc", lag=2, **Z)
    assert tr.baseline == "constant"
    info = tr.calibrate()
    mu0, eps = float(tr.critic.mu0), float(tr.cfg["adv_norm_eps"])
    assert mu0 == info["mu0"]
    seen = {}
    collect, step, fit = tr.collect, tr.actor_step, tr.fit_critic

    def spy_collect():
        out = collect()
        seen["batch"] = out[1]
        return out

    def spy_step(coef, terms, ent, ext=None):
        seen["coef"] = coef.detach().clone()
        return step(coef, terms, ent, ext)

    def spy_fit(X, target):
        seen["target"] = target.detach().clone()
        with torch.no_grad():
            seen["critic_ptp"] = float(np.ptp(tr.critic(X).numpy()))
        return fit(X, target)

    monkeypatch.setattr(tr, "collect", spy_collect)
    monkeypatch.setattr(tr, "actor_step", spy_step)
    monkeypatch.setattr(tr, "fit_critic", spy_fit)
    crit0 = [p.detach().clone() for p in tr.critic.parameters()]
    for _ in range(3):
        m = tr.train_round()
        tr.round += 1
        b = seen["batch"]
        G = discounted_returns(b.reward, b.valid, tr.gamma)[b.valid]
        A_raw = G - mu0                                                   # MC return-to-go minus a constant
        assert m["adv_raw_mean"] == pytest.approx(A_raw.mean(), rel=1e-10, abs=1e-9)
        assert m["adv_raw_std"] == pytest.approx(A_raw.std(), rel=1e-10)
        np.testing.assert_allclose(seen["coef"].numpy(), (A_raw - A_raw.mean()) / (A_raw.std() + eps), atol=1e-9)
        np.testing.assert_allclose(seen["target"].numpy(), G, rtol=1e-10, atol=1e-8)   # lambda-return at lambda=1
        assert seen["critic_ptp"] > 1e-6                                  # the fitted critic is state dependent ...
        assert m["value_bias_vs_mc"] == pytest.approx(mu0 - G.mean())    # ... but the logged baseline is mu0
        assert abs(m["value_ev_vs_mc"]) < 1e-9                            # a constant explains no return variance
        np.testing.assert_allclose(m["value_rmse_vs_mc"], np.sqrt(((G - mu0) ** 2).mean()))
    assert any(not torch.equal(p0, p) for p0, p in zip(crit0, tr.critic.parameters()))   # critic still fitted
    assert float(tr.critic.mu0) == mu0


@pytest.mark.parametrize("task", ["lunar", "hopper"])
def test_diag_recompute_matches_trainer_constant_baseline(M, tmp_path, monkeypatch, task):
    tr = make(M, tmp_path, task, "tis_gae_sc", lag=2, nominal=9000, **Z)
    assert tr.run() == "complete"
    rows = {r["diag_checkpoint"]: r for r in read_jsonl(tr.run_dir / "metrics.jsonl") if r["diag_checkpoint"]}
    assert len(rows) >= 2
    for name, row in rows.items():
        d = D.load_diag(tr.run_dir, name)
        assert d["cfg"]["baseline"] == "constant"
        assert d["adv_stats"] == pytest.approx((row["adv_raw_mean"], row["adv_raw_std"]), rel=1e-12, abs=1e-12)
        b, mu0 = d["batch"], float(d["critic"].mu0)
        A_raw = discounted_returns(b["reward"], b["valid"], float(d["cfg"]["gamma"]))[b["valid"]] - mu0
        np.testing.assert_allclose(d["A_used"], (A_raw - A_raw.mean()) / (A_raw.std() + float(d["cfg"]["adv_norm_eps"])),
                                   atol=1e-9)
        # sensitivity: the saved critic's GAE would NOT reproduce the logged statistics
        V = np.zeros(b["valid"].shape)
        with torch.no_grad():
            V[b["valid"]] = d["critic"](d["X"]).numpy()
        Ac = gae_advantages(b["reward"], V, b["valid"], b["objective_terminal"], 0.99, 1.0)[0][b["valid"]]
        assert abs(Ac.std() - row["adv_raw_std"]) > 1e-6 * row["adv_raw_std"]
    name = "diag_050" if "diag_050" in rows else sorted(rows)[-1]
    if task == "lunar":
        r = D.frozen_buffer_check(tr.run_dir, name)
        assert r["identity_max_abs_err"] < 1e-10 * max(1.0, r["g_base_norm"])
        return
    # clone_check (Gaussian): constant baseline -> continuation advantages do not depend on the critic network
    ref = D.clone_check(tr.run_dir, name, n_prefix=2, n_cont=2)
    load = D.load_diag

    def perturbed(run_dir, nm, as_critic=False):
        d = load(run_dir, nm)
        with torch.no_grad():
            for p in d["critic"].parameters():                            # moves critic(x); mu0 is a buffer
                p.add_(0.5)
        if as_critic:
            d["cfg"]["baseline"] = "critic"
        return d

    monkeypatch.setattr(D, "load_diag", perturbed)
    assert D.clone_check(tr.run_dir, name, n_prefix=2, n_cont=2)["rows"] == ref["rows"]
    monkeypatch.setattr(D, "load_diag", lambda rd, nm: perturbed(rd, nm, as_critic=True))
    alt = D.clone_check(tr.run_dir, name, n_prefix=2, n_cont=2)["rows"]
    assert [x["E_A_raw"] for x in alt] != [x["E_A_raw"] for x in ref["rows"]]


@pytest.mark.parametrize("method", ["vtrace", "vtrace_sc", "ppo"])
def test_constant_baseline_only_for_tis_gae(M, tmp_path, method):
    with pytest.raises(ValueError, match="tis_gae only"):
        FollowupTrainer(small_spec("lunar", method, baseline="constant"), M, tmp_path)


def test_unknown_baseline_rejected(M, tmp_path):
    with pytest.raises(ValueError, match="baseline must be"):
        FollowupTrainer(small_spec("lunar", "tis_gae", baseline="oracle"), M, tmp_path)


def test_np_matrix_critic_levels(tmp_path):
    """The pre-registered NP matrix: default level -> critic baseline; level Z -> constant baseline, lambda 1."""
    NP = load_matrix(ROOT / "configs" / "next_phase" / "experiment_matrix.yaml")
    levels = NP["next_phase"]["critic_levels"]
    tr = FollowupTrainer(small_spec("lunar", "tis_gae", lag=16, **levels["N"]), NP, tmp_path / "n")
    assert tr.baseline == "critic" and tr.cfg["gae_lambda"] == 0.95
    tz = FollowupTrainer(small_spec("lunar", "tis_gae_sc", lag=16, **levels["Z"]), NP, tmp_path / "z")
    assert tz.baseline == "constant" and tz.cfg["gae_lambda"] == 1.0
