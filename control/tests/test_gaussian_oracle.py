"""Gaussian quadratic-bandit and Gaussian-centre oracle tests (PROPOSAL.md 2.5, 5.1, 11).

Exact identities: float64, 1e-10 absolute (finite differences 1e-7).  Monte Carlo: fixed seeds, 5 SE.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy.integrate import quad

from sc_rl import oracles_gaussian as og
from sc_rl.estimators import gaussian_actor_terms

TOL = 1e-10
MISMATCH = [(0.5, 0.0), (0.0, 0.3), (0.0, -0.3), (0.7, -0.25)]


def _pq(dim, mm, seed=0):
    p = og.random_learner(dim, seed)
    return p, og.mismatched_behavior(p, *mm)


@pytest.mark.parametrize("dim", [1, 2, 8])
def test_quadratic_bandit_analytic_J_and_gradient(dim):
    bandit = og.random_quadratic_bandit(dim, seed=1, offset=3.0)
    p = og.random_learner(dim, 1)
    g = og.analytic_gradient(bandit, p)
    assert np.abs(og.autograd_gradient(bandit, p) - g).max() < TOL
    assert np.abs(og.expected_update(bandit, p, p, "pg") - g).max() < TOL      # E_p[r z] by exact quadrature
    u, w = og.gh_tensor(p, 3)
    assert abs(w @ bandit.reward(u) - bandit.value(p)) < TOL                    # analytic J vs quadrature


@pytest.mark.parametrize("dim", [1, 2, 8])
@pytest.mark.parametrize("mm", MISMATCH)
def test_gaussian_analytic_center_vs_fd_and_quadrature(dim, mm):
    p, q = _pq(dim, mm)
    m1 = og.center_analytic(p, q)
    assert np.abs(og.center_autograd(p, q) - m1).max() < 1e-12          # grad of the production C_1 = E_q[z]
    assert np.abs(og.center_finite_difference(p, q) - m1).max() < 1e-7
    assert np.abs(og.center_quadrature(p, q, n=6) - m1).max() < 1e-12
    if dim <= 2:
        u, w = og.gh_tensor(q, 6)
        assert np.abs(w @ og.score(p, u) - m1).max() < 1e-12            # full tensor rule, not just per-dim
    # on-policy: centre vanishes exactly
    assert np.abs(og.center_analytic(p, p)).max() < 1e-15


@pytest.mark.parametrize("dim", [1, 2, 8])
def test_gaussian_conditional_baseline_identity_and_is(dim):
    bandit = og.random_quadratic_bandit(dim, seed=2)
    p, q = _pq(dim, (0.7, -0.25), seed=2)
    g = og.analytic_gradient(bandit, p)
    for b in (0.0, bandit.value(q), bandit.value(p) - 2.0):
        res = og.conditional_identity_gaussian(bandit, p, q, b)
        assert res["decomposition_error"] < TOL and res["centered_minus_cov_error"] < TOL
        assert np.abs(og.expected_update(bandit, p, q, "is", b) - g).max() < TOL
    # SC removes exactly the drift (V^q - b) m_1: invariant to an action-independent offset in expectation
    sc0 = og.expected_update(bandit, p, q, "sc", 0.0)
    shifted = og.QuadraticBandit(bandit.center, bandit.M, offset=10.0)
    assert np.abs(og.expected_update(shifted, p, q, "sc", 0.0) - sc0).max() < 1e-9
    assert np.linalg.norm(og.expected_update(shifted, p, q, "pg", 0.0) - og.expected_update(bandit, p, q, "pg", 0.0)) > 1


@pytest.mark.parametrize("dim", [1, 2, 8])
@pytest.mark.parametrize("mm", MISMATCH)
def test_is_and_sc_expectations_genuinely_use_q_rho_and_b(dim, mm):
    """IS is integrated under q with rho explicit; SC goes through the production surrogate with b used."""
    bandit = og.random_quadratic_bandit(dim, seed=3, offset=2.0)
    p, q = _pq(dim, mm, seed=3)
    g = og.analytic_gradient(bandit, p)
    u, w = og.gh_tensor(q, 3)
    z, m1 = og.score(p, u), og.center_analytic(p, q)
    for b in (0.0, bandit.value(q), -7.0):
        is_b = og.expected_update(bandit, p, q, "is", b)
        assert np.abs(is_b - g).max() < TOL                                                 # E_q[rho (r-b) z] = g_*
        assert np.abs(og.is_update_q_quadrature(bandit, p, q, b, 2 * og.IS_NODES) - is_b).max() < 1e-12  # converged
        # production SC surrogate == literal E_q[(r - b)(z - m_1)] on the same exact rule
        direct = np.einsum("n,n,nk->k", w, bandit.reward(u) - b, z - m1)
        assert np.abs(og.expected_update(bandit, p, q, "sc", b) - direct).max() < TOL
    # dropping rho (plain behavior PG) is far from g_*: the IS check is not vacuous
    assert np.linalg.norm(og.expected_update(bandit, p, q, "pg", 0.0) - g) > 1e-2
    assert np.abs(og.m_rho_q_quadrature(p, q)).max() < 1e-13 and np.abs(m1).max() > 1e-2


@pytest.mark.parametrize("mm", MISMATCH)
@pytest.mark.parametrize("cap", [1.0, 2.0, 5.0])
def test_tis_center_truth_1d_vs_adaptive_quadrature(mm, cap):
    p, q = _pq(1, mm)
    truth = og.tis_center_truth(p, q, cap)["value"]
    a, b, c = og._logratio_coeffs(p, q, 0)
    kinks = [x for lo, hi in og._quad_ge(a, b, c - math.log(cap)) for x in (lo, hi) if math.isfinite(x)]

    def f(x, k):
        u = np.array([[x]])
        rho = math.exp(p.logpdf(u)[0] - q.logpdf(u)[0])
        return math.exp(q.logpdf(u)[0]) * min(rho, cap) * og.score(p, u)[0, k]

    lo, hi = q.mu[0] - 30 * q.std[0], q.mu[0] + 30 * q.std[0]
    ref = [quad(f, lo, hi, args=(k,), points=kinks or None, epsabs=1e-13, epsrel=1e-12, limit=500)[0] for k in (0, 1)]
    assert np.abs(truth - ref).max() < 1e-9


def test_tis_center_truth_2d_consistency_and_gh_convergence():
    p1, q1 = _pq(1, (0.7, -0.25))
    p2 = og.DiagGaussian(np.r_[p1.mu, 0.3], np.r_[p1.log_std, -0.2])
    q2 = og.DiagGaussian(np.r_[q1.mu, 0.3], np.r_[q1.log_std, -0.2])  # dim 2 identical: rho depends on u_1 only
    t1 = og.tis_center_truth(p1, q1, 2.0)["value"]
    t2 = og.tis_center_truth(p2, q2, 2.0)["value"]
    assert np.abs(t2 - [t1[0], 0.0, t1[1], 0.0]).max() < 1e-12 and np.abs(t1).max() > 0.05
    p, q = _pq(2, (0.7, -0.25))
    assert np.abs(og.tis_center_truth(p, q, math.inf)["value"]).max() == 0.0     # m_rho = 0
    tr = og.tis_center_truth(p, q, 2.0)
    assert np.abs(og.tis_center_truth(p, q, 2.0, epsrel=1e-9)["value"] - tr["value"]).max() < 1e-8
    errs = [np.abs(og.tis_center_gh(p, q, 2.0, n) - tr["value"]).max() for n in (8, 32, 128)]
    assert errs[-1] < errs[0] and errs[-1] < 2e-3   # slow (kinked integrand) but converging to the truth
    # an independent plain-numpy Monte Carlo of E_q[min(rho, c) z] agrees within 5 SE
    g = np.random.default_rng(3)
    u = q.mu + q.std * g.standard_normal((400_000, 2))
    x = np.minimum(np.exp(p.logpdf(u) - q.logpdf(u)), 2.0)[:, None] * og.score(p, u)
    assert np.all(np.abs(x.mean(0) - tr["value"]) < 5 * x.std(0, ddof=1) / math.sqrt(len(x)))


def test_weighted_center_is_not_mean_weight_times_bare_center():
    p, q = _pq(1, (0.7, -0.25))
    cap = 2.0
    m_w = og.tis_center_truth(p, q, cap)["value"]
    a, b, c = og._logratio_coeffs(p, q, 0)
    P, Q = og._dim_parts(p, q, 0, math.log(cap))
    mean_w = P[0] + cap * Q[0]                          # E_q[min(rho, c)] exactly
    assert 0 < mean_w < 1
    assert np.linalg.norm(m_w - mean_w * og.center_analytic(p, q)) > 1e-2


@pytest.mark.parametrize("dim", [1, 2])
def test_mc_centers_unbiased_and_variance_scales_as_one_over_K(dim):
    p, q = _pq(dim, (0.5, -0.3), seed=4)
    truth = og.tis_center_truth(p, q, 2.0)["value"]
    for mode in og.MODES:
        vk = []
        for K in (4, 16, 64):
            r = og.mc_center(p, q, 2.0, K, mode, 8192, seed=11, timing_reps=1)
            assert np.all(np.abs(r["mean"] - truth) < 5 * r["se"]), (mode, K)
            vk.append(r["var_trace"] * K)
        assert max(abs(v / vk[0] - 1) for v in vk) < 0.2    # exact 1/K law up to sampling error of the variances
    rc = og.mc_center(p, q, 2.0, 16, "cv", 8192, seed=12, timing_reps=1)
    rd = og.mc_center(p, q, 2.0, 16, "direct", 8192, seed=12, timing_reps=1)
    assert np.all(np.abs(rc["mean"] - rd["mean"]) < 5 * np.sqrt(rc["se"] ** 2 + rd["se"] ** 2))


def test_mc_centers_8d_cv_and_direct_agree():
    p, q = _pq(8, (0.5, -0.3), seed=5)
    rc = og.mc_center(p, q, 2.0, 16, "cv", 4096, seed=13, timing_reps=1)
    rd = og.mc_center(p, q, 2.0, 16, "direct", 4096, seed=14, timing_reps=1)
    assert np.all(np.abs(rc["mean"] - rd["mean"]) < 5 * np.sqrt(rc["se"] ** 2 + rd["se"] ** 2))


def test_cv_residual_is_zero_on_policy():
    p = og.random_learner(2, 6)
    r = og.mc_center(p, p, 2.0, 16, "cv", 512, seed=1, timing_reps=1)
    assert np.abs(r["estimates"]).max() < 1e-12            # w = 1: no Monte Carlo noise at all
    r = og.mc_center(p, p, 2.0, 16, "direct", 512, seed=1, timing_reps=1)
    assert r["var_trace"] > 1e-2                           # the direct estimator is noisy there


@pytest.mark.parametrize("dim", [1, 8])
def test_exact_is_center_identity(dim):
    p, q = _pq(dim, (0.7, -0.25))
    res = og.is_center_identity(p, q)
    assert res["correction_max_abs"] == 0.0 and not res["correction_requires_grad"]
    assert res["is_sc_minus_is_max_abs"] == 0.0                # by construction of the production surrogate
    assert res["m_rho_q_quadrature_max_abs"] < 1e-13 and res["m_1_max_abs"] > 1e-2  # the identity, under q


@pytest.mark.parametrize("dim", [1, 8])
def test_executed_action_as_only_center_sample_negative_control(dim):
    p, q = _pq(dim, (0.7, -0.25))
    res = og.executed_action_center_control(p, q, 2.0)
    assert res["proper_update_rms"] > 0.1
    assert res["direct_reused_update_max_abs"] < 1e-12       # the actor update collapses to zero
    assert res["cv_reused_minus_bare_sc_max_abs"] < 1e-12    # the TIS weights disappear (bare SC)
    assert res["cv_reused_minus_proper_rms"] > 0.1


def test_auxiliary_stream_independent_of_rollout_and_K():
    res = og.aux_stream_independence(seed=7, n_states=4096, dim=2, Ks=(4, 16, 64))
    assert res["rollout_draws_unchanged_by_K"] and res["aux_equal_to_executed"] == 0
    assert res["max_abs_corr_z"] < 5
    # the production surrogate only reads the aux tensor it is given: the centre does not depend on u
    p, q = _pq(2, (0.5, -0.3))
    roll, aux = og.draw_rollout_and_aux(7, 64, 2, 16)
    rows = lambda x, g=False: torch.as_tensor(x).expand(64, -1).clone().requires_grad_(g)  # noqa: E731
    outs = []
    for u_noise in (roll, -roll):
        u = rows(q.mu) + rows(q.log_std).exp() * torch.as_tensor(u_noise)
        mu, ls = rows(p.mu, True), rows(p.log_std, True)
        t = gaussian_actor_terms(mu, ls, rows(q.mu), rows(q.log_std), u, "tis", True, 2.0, torch.as_tensor(aux))
        outs.append(torch.cat(torch.autograd.grad(t.correction.sum(), [mu, ls]), 1))
    assert torch.equal(outs[0], outs[1])


def test_gaussian_suite_smoke(tmp_path):
    cfg = {"dims": [1, 2, 8], "aux_k": [4, 16], "n_states": 2048, "gh_nodes": [8, 32], "k_ref": 128,
           "mismatch": {"mean": [0.5, 0.0], "both": [0.5, -0.3]}}
    res = og.gaussian_suite(tmp_path, cfg)
    assert res["checks"] and all(v is True for v in res["checks"].values()), res["checks"]
    assert (tmp_path / "gaussian_center_variance.png").stat().st_size > 10_000
    assert (tmp_path / "results.json").exists()
    assert {r["dim"] for r in res["truths"]} == {1, 2}       # 8-D: controlled MC only, no claimed truth
