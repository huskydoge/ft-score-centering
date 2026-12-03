"""Follow-up actor-critic acceptance checks (FOLLOWUP_PROPOSAL.md section 7, items 2-7)."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch

from sc_rl.estimators import categorical_actor_terms, gaussian_actor_terms
from sc_rl.followup.config import FURunSpec, load_matrix
from sc_rl.followup.core import (BehaviorPolicy, ObsNormalizer, SlotEnvs, build_actor, collect_batch, features,
                                 make_snapshot)
from sc_rl.followup.trainer import FollowupTrainer
from sc_rl.rollouts import discounted_returns
from sc_rl.train_ppo import gae_advantages
from sc_rl.train_vtrace import batch_vtrace_targets
from sc_rl.utils import read_jsonl

TIMING = {"round_seconds", "wall_seconds", "collect_seconds", "update_seconds", "aux_draw_seconds"}


@pytest.fixture(scope="module")
def M():
    return load_matrix()


def small_spec(task, method, lag=0, seed=0, nominal=12000, run_id=None, **ov):
    cal = {"transitions": 1500, "max_epochs": 3, "val_frac": 0.2, "sigma_floor": 0.01, "target": "mc_return"}
    o = {"actor_lr": 1e-3, "calibration": cal, "batch_target_transitions": 1024, "per_sample_every_rounds": 1,
         "eval": {"episodes": 2, "final_episodes": 2, "det_final_episodes": 1}}
    o.update(ov)
    return FURunSpec(run_id or f"t.{task}.{method}.L{lag}.s{seed}", "test", "test", task, method, seed, lag, nominal, o)


def make(M, tmp_path, *a, **k):
    tr = FollowupTrainer(small_spec(*a, **k), M, tmp_path)
    tr.cfg["eval_env_seeds"] = tr.cfg["eval_env_seeds"][:2]
    tr.cfg["final_eval_env_seeds"] = tr.cfg["final_eval_env_seeds"][:2]
    tr.cfg["det_eval_env_seeds"] = tr.cfg["det_eval_env_seeds"][:1]
    return tr


# ----------------------------------------------------------------------------- collector / time


@pytest.mark.parametrize("env_id", ["LunarLander-v3", "Hopper-v5"])
def test_collector_complete_episodes_and_per_episode_time(env_id):
    env = SlotEnvs(env_id, 3, 1000)
    actor = build_actor(env, {}, [8, 8], 0)
    norm = ObsNormalizer(env.raw_dim)
    beh = BehaviorPolicy(actor, make_snapshot(0, actor, norm))
    ctr = iter(range(10**6))
    b = collect_batch(env, beh, 700, lambda: (next(ctr) + 5, 0), np.random.default_rng(0))
    assert b.n_transitions >= 700
    v = b.valid
    assert (v[:, 1:] <= v[:, :-1]).all()                                # valid prefix per row
    for k in range(v.shape[0]):
        n = b.length[k]
        np.testing.assert_allclose(b.ttg[k, :n], (1000 - np.arange(n)) / 1000)   # own episode time, not global
        assert b.objective_terminal[k, n - 1] and b.objective_terminal[k].sum() == 1
        assert b.terminated[k, n - 1] or b.truncated[k, n - 1]
    # episodes are only launched while fewer than `target` transitions were collected
    starts = np.cumsum(np.r_[0, b.length[:-1]])
    assert len(b.length) <= 3 + int((starts < 700).sum())
    # recorded behaviour log-prob is the density of the recorded distribution at the taken (latent) action
    if beh.kind == "categorical":
        np.testing.assert_allclose(b.behavior_logp[v], b.logq[v][np.arange(v.sum()), b.action[v]])
    else:
        u, mu, ls = b.latent[v], b.mu_q[v], b.log_std_q[v]
        dens = -0.5 * ((((u - mu) / np.exp(ls)) ** 2) + 2 * ls + math.log(2 * math.pi)).sum(-1)
        np.testing.assert_allclose(b.behavior_logp[v], dens, atol=1e-10)
        np.testing.assert_allclose(b.action[v], np.tanh(u) * beh.scale + beh.bias)


def test_slot_env_horizon_is_objective_terminal():
    env = SlotEnvs("Hopper-v5", 1, 5)                    # short task horizon: forced truncation at H
    env.reset_slot(0, 3)
    flags = [env.step_slot(0, np.zeros(3))[2] for _ in range(5)]
    assert flags[-1] and not any(flags[:-1])


# ----------------------------------------------------------------------------- normaliser / snapshots


def test_lag0_learner_equals_behavior_and_norm_frozen(M, tmp_path):
    for task in ("lunar", "hopper"):
        tr = make(M, tmp_path, task, "tis_gae_sc", lag=0)
        tr.calibrate()
        v0 = tr.norm.version
        for _ in range(3):
            snap = tr.ring.sampler()
            assert snap.norm_state["version"] == tr.norm.version            # learner == sampler at lag 0
            m = tr.train_round()
            tr.round += 1
            assert m["realized_lag"] == 0 and m["pre_ratio_max_abs_dev"] < 1e-12
            assert m["center_grad_norm"] < 1e-10 * max(1.0, m["main_grad_norm"])  # p = q: weighted centre is zero
        assert tr.norm.version == v0 + 3                                      # stats move only after each update


def test_lag_ring_realized_age(M, tmp_path):
    tr = make(M, tmp_path, "lunar", "tis_gae", lag=2)
    tr.calibrate()
    ages = []
    for _ in range(5):
        ages.append(tr.train_round()["realized_lag"])
        tr.round += 1
    assert ages == [0, 1, 2, 2, 2]


def test_paired_methods_share_init_and_calibration(M, tmp_path):
    a = make(M, tmp_path / "a", "hopper", "tis_gae", lag=3, seed=5)
    b = make(M, tmp_path / "b", "hopper", "tis_gae_sc", lag=3, seed=5)
    ia, ib = a.calibrate(), b.calibrate()
    for k in ("critic_hash", "actor_hash", "norm_hash", "mu0", "sigma0", "best_epoch", "transitions"):
        assert ia[k] == ib[k], k
    sa, ba, _ = a.collect()
    sb, bb, _ = b.collect()
    np.testing.assert_array_equal(ba.raw_obs, bb.raw_obs)
    np.testing.assert_array_equal(ba.latent, bb.latent)


# ----------------------------------------------------------------------------- estimators on real batches


def test_exact_is_center_zero_and_tis_sc_form():
    """Categorical: exact IS centre is identically zero; TIS centre = sum_b q_b min(rho_b, c) z_b (A (w z - m_w))."""
    torch.manual_seed(0)
    logits = torch.randn(6, 4, dtype=torch.float64, requires_grad=True)
    logq = torch.log_softmax(torch.randn(6, 4, dtype=torch.float64), -1)
    a = torch.randint(0, 4, (6,))
    logp = torch.log_softmax(logits, -1)
    t_is = categorical_actor_terms(logp, logq, a, "is", True, 2.0)
    (g,) = torch.autograd.grad(t_is.correction.sum(), logits, retain_graph=True)
    assert g.abs().max() < 1e-12
    t = categorical_actor_terms(logp, logq, a, "tis", True, 2.0)
    (gc,) = torch.autograd.grad(t.correction.sum(), logits, retain_graph=True)
    p, q = logp.detach().exp(), logq.exp()
    w = torch.minimum(p / q, torch.tensor(2.0, dtype=torch.float64))
    # d/dlogits sum_b q_b w_b log p_b = q w - p * sum(q w)
    expect = q * w - p * (q * w).sum(-1, keepdim=True)
    assert torch.allclose(gc, expect, atol=1e-12)


def test_gaussian_center_zero_on_policy():
    torch.manual_seed(1)
    mu = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
    ls = torch.full((5, 3), -0.5, dtype=torch.float64, requires_grad=True)
    u = (mu.detach() + 0.6 * torch.randn(5, 3, dtype=torch.float64))
    aux = torch.randn(5, 16, 3, dtype=torch.float64)
    t = gaussian_actor_terms(mu, ls, mu.detach(), ls.detach(), u, "tis", True, 2.0, aux)
    g = torch.autograd.grad(t.correction.sum(), (mu, ls))
    assert max(float(x.abs().max()) for x in g) < 1e-12              # w = 1: analytic m1 = 0, residual (w-1) z = 0


def test_frozen_buffer_identity_on_real_checkpoint(M, tmp_path):
    from sc_rl.followup.diagnose import frozen_buffer_check

    for task, method in (("lunar", "vtrace_sc"), ("hopper", "tis_gae_sc")):
        tr = make(M, tmp_path, task, method, lag=3, nominal=9000)
        assert tr.run() == "complete"
        r = frozen_buffer_check(tr.run_dir, "diag_050")
        assert r is not None and r["norm_mean_A_m"] > 0
        assert r["identity_max_abs_err"] < 1e-10 * max(1.0, r["g_base_norm"])
        assert r["mean_norm_A_m"] >= r["norm_mean_A_m"]


def test_frozen_step_variants_start_from_the_same_adam_state(M, tmp_path):
    """Lag 0 (p = q): the centre is zero, so the base and SC one-step updates must coincide exactly."""
    from sc_rl.followup.diagnose import frozen_buffer_check

    tr = make(M, tmp_path, "lunar", "tis_gae_sc", lag=0, nominal=9000)
    assert tr.run() == "complete"
    r = frozen_buffer_check(tr.run_dir, "diag_050")
    assert r["norm_mean_A_m"] < 1e-12
    assert r["base_step_kl"] == pytest.approx(r["sc_step_kl"], rel=1e-9, abs=1e-15)
    assert r["step_param_diff_norm"] < 1e-12 and r["step_kl_base_vs_sc"] < 1e-15


# ----------------------------------------------------------------------------- GAE / V-trace


def _episodes(rng, B=4, H=12):
    L = rng.integers(3, H + 1, size=B)
    valid = np.arange(H)[None] < L[:, None]
    obj = np.zeros_like(valid)
    obj[np.arange(B), L - 1] = True
    return rng.standard_normal((B, H)) * valid, valid, obj


def test_gae_lambda1_is_mc_minus_v_no_bootstrap_at_end():
    rng = np.random.default_rng(0)
    r, valid, obj = _episodes(rng)
    V = rng.standard_normal(r.shape) * valid
    A, ret = gae_advantages(r, V, valid, obj, 0.99, 1.0)
    G = discounted_returns(r, valid, 0.99)
    np.testing.assert_allclose(A[valid], (G - V)[valid], atol=1e-12)
    last = np.nonzero(obj)
    np.testing.assert_allclose(gae_advantages(r, V, valid, obj, 0.99, 0.95)[0][last], (r - V)[last])


def test_vtrace_actor_coefficient_has_rho_once():
    rng = np.random.default_rng(1)
    r, valid, obj = _episodes(rng)
    V = rng.standard_normal(r.shape) * valid
    log_rho = 0.7 * rng.standard_normal(r.shape) * valid
    vt = batch_vtrace_targets(r, valid, obj, V, log_rho, 0.99, 1.0, 1.0, 1.0, 1.0)
    w = np.minimum(np.exp(log_rho), 1.0)
    np.testing.assert_allclose(vt.pg_advantages[valid], (w * vt.q_minus_v)[valid])
    vs_next = np.zeros_like(V)
    vs_next[:, :-1] = vt.vs[:, 1:]
    nonterm = valid & ~obj
    np.testing.assert_allclose(vt.q_minus_v[valid], (r + 0.99 * nonterm * vs_next - V)[valid], atol=1e-12)
    # on-policy, rho = 1, lambda = 1: V-trace targets are the MC returns
    vt0 = batch_vtrace_targets(r, valid, obj, V, np.zeros_like(V), 0.99, 1.0, 1.0, 1.0, 1.0)
    np.testing.assert_allclose(vt0.vs[valid], discounted_returns(r, valid, 0.99)[valid], atol=1e-12)


def test_vtrace_trainer_uses_unweighted_coefficient(M, tmp_path, monkeypatch):
    """Trainer's actor coefficient is q_minus_v; the native gradient then equals pg_adv * z (rho once)."""
    tr = make(M, tmp_path, "lunar", "vtrace", lag=3)
    tr.calibrate()
    seen = {}
    orig = tr.actor_step

    def spy(coef, terms, ent, ext=None):
        seen["coef"], seen["w"] = coef.detach().clone(), terms.weight.detach().clone()
        return orig(coef, terms, ent, ext)

    monkeypatch.setattr(tr, "actor_step", spy)
    for _ in range(4):
        m = tr.train_round()
        tr.round += 1
    assert abs(m["pg_adv_mean"] - float((seen["w"] * seen["coef"]).mean())) < 1e-9
    assert float(seen["w"].max()) <= 1.0 + 1e-12


# ----------------------------------------------------------------------------- calibration / targets


def test_critic_targets_normalised_and_actor_in_physical_units(M, tmp_path):
    tr = make(M, tmp_path, "lunar", "tis_gae", lag=0)
    info = tr.calibrate()
    c = tr.critic
    assert float(c.mu0) == pytest.approx(info["mu0"]) and float(c.sigma0) == pytest.approx(info["sigma0"])
    x = torch.randn(7, tr.env.obs_dim, dtype=torch.float64)
    assert torch.allclose(c(x), c.mu0 + c.sigma0 * c.forward_norm(x))
    assert torch.allclose(c.to_norm(c(x)), c.forward_norm(x))
    assert abs(info["val_bias"]) < 3 * info["sigma0"]
    # the actor's raw advantage is in reward units: scaling rewards scales A_raw, A_used is scale free
    rng = np.random.default_rng(0)
    r, valid, obj = _episodes(rng)
    V = rng.standard_normal(r.shape) * valid
    A1 = gae_advantages(r, V, valid, obj, 0.99, 0.95)[0][valid]
    A2 = gae_advantages(10 * r, 10 * V, valid, obj, 0.99, 0.95)[0][valid]
    np.testing.assert_allclose(A2, 10 * A1, atol=1e-10)
    n = lambda a: (a - a.mean()) / (a.std() + 1e-8)  # noqa: E731
    np.testing.assert_allclose(n(A2), n(A1), atol=1e-6)


def test_ppo_refuses_lag_and_sc(M, tmp_path):
    with pytest.raises(ValueError):
        make(M, tmp_path, "lunar", "ppo", lag=2)


# ----------------------------------------------------------------------------- resume


def test_resume_matches_uninterrupted_run(M, tmp_path):
    full = make(M, tmp_path / "a", "hopper", "tis_gae_sc", lag=2, nominal=9000, run_id="r")
    assert full.run() == "complete"
    part = make(M, tmp_path / "b", "hopper", "tis_gae_sc", lag=2, nominal=9000, run_id="r",
                checkpoint_every_rounds=1)
    full2 = make(M, tmp_path / "c", "hopper", "tis_gae_sc", lag=2, nominal=9000, run_id="r",
                 checkpoint_every_rounds=1)
    assert full2.run() == "complete"
    assert part.run(stop_after_rounds=3) == "interrupted"
    again = make(M, tmp_path / "b", "hopper", "tis_gae_sc", lag=2, nominal=9000, run_id="r",
                 checkpoint_every_rounds=1)
    assert again.run() == "complete"
    clean = lambda rs: [{k: v for k, v in r.items() if k not in TIMING} for r in rs]  # noqa: E731
    ma = clean(read_jsonl(full2.run_dir / "metrics.jsonl"))
    mb = clean(read_jsonl(again.run_dir / "metrics.jsonl"))
    assert len(ma) == len(mb) and ma == mb
    ea = [e["learner"]["undisc_return"] for e in read_jsonl(full2.run_dir / "eval.jsonl")]
    eb = [e["learner"]["undisc_return"] for e in read_jsonl(again.run_dir / "eval.jsonl")]
    assert ea == eb


def test_split_half_unbiased_centre_norm(M, tmp_path):
    """Categorical: the split-half value equals the plain norm (exact centre).  Gaussian without truncation
    (rho < 2 everywhere): the true weighted centre is E_p[z] = 0, the K-sample norm is pure noise, and the mean
    of <g_A, g_B> over independent auxiliary draws is ~0 while the mean squared plain norm is not."""
    tr = make(M, tmp_path / "c", "lunar", "tis_gae", lag=2)
    tr.calibrate()
    for _ in range(4):
        m = tr.train_round()
        tr.round += 1
    assert abs(m["center_grad_norm_unbiased"] - m["center_grad_norm"]) <= 1e-12 + 1e-9 * m["center_grad_norm"]
    torch.manual_seed(0)
    mu = torch.randn(64, 3, dtype=torch.float64, requires_grad=True)
    ls = torch.full((64, 3), -0.5, dtype=torch.float64, requires_grad=True)
    mu_q = mu.detach() + 0.02 * torch.randn(64, 3, dtype=torch.float64)
    ls_q = ls.detach().clone()
    u = mu_q + ls_q.exp() * torch.randn(64, 3, dtype=torch.float64)
    A = torch.randn(64, dtype=torch.float64)
    inner, sq = [], []
    for _ in range(300):
        aux = torch.randn(64, 16, 3, dtype=torch.float64)
        g = []
        for a in (aux[:, :8], aux[:, 8:], aux):
            t = gaussian_actor_terms(mu, ls, mu_q, ls_q, u, "tis", True, 2.0, a)
            assert float(t.weight.max()) < 2.0                      # no truncation: true centre is exactly zero
            g.append(torch.cat([x.flatten() for x in torch.autograd.grad((A * t.correction).mean(), (mu, ls))]))
        inner.append(float(g[0] @ g[1]))
        sq.append(float(g[2] @ g[2]))
    se = np.std(inner) / np.sqrt(len(inner))
    assert abs(np.mean(inner)) < 4 * se                             # unbiased for ||true centre||^2 = 0
    assert np.mean(sq) > 10 * 4 * se                                # the plain K-sample norm is biased upward
