"""Exact categorical-bandit oracle tests (PROPOSAL.md section 11).

float64 identities use 1e-10 absolute tolerances; Monte Carlo checks use fixed seeds and 5 standard errors.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from sc_rl import oracles_bandit as ob
from sc_rl.estimators import SupportError, categorical_actor_terms

TOL = 1e-10
ROOT = Path(__file__).resolve().parents[1]
CAPS = (1.0, 2.0, 5.0, math.inf)


@pytest.fixture(scope="module")
def pairs() -> dict:
    return {
        "tab1": ob.random_pair(1, 8, 0.1, seed=1, sigma_r=0.5),
        "tab4": ob.random_pair(4, 8, 0.1, seed=2, sigma_r=0.5),
        "shared4": ob.random_pair(4, 8, 0.1, seed=3, param_kind="shared_linear", sigma_r=0.5),
        "tab4_32": ob.random_pair(4, 32, 0.5, seed=4, sigma_r=0.0),
    }


def _all_baselines(pair, offset=0.0):
    return {bl: ob.baseline_values(pair, bl, offset, eps=0.7) for bl in ob.BASELINES}


# ----------------------------------------------------------------------------
# targets and construction
# ----------------------------------------------------------------------------


def test_true_gradient_closed_form_and_finite_difference(pairs):
    pair = pairs["tab4"]
    closed = (pair.d[:, None] * pair.p * (pair.bandit.r - pair.vp()[:, None])).ravel()
    assert np.abs(pair.g_star - closed).max() < TOL
    sp = pairs["shared4"]
    h = 1e-6
    fd = np.array([(sp.J_at(sp.theta + h * e) - sp.J_at(sp.theta - h * e)) / (2 * h)
                   for e in torch.eye(sp.n_params, dtype=torch.float64)])
    assert np.abs(sp.g_star - fd).max() < 1e-8


def test_kl_bisection_hits_targets_and_rejects_unreachable():
    for kl in (0.0, 0.001, 0.01, 0.1, 0.5):
        pair = ob.random_pair(4, 8, kl, seed=5)
        diag = ob.ratio_diagnostics(pair)
        assert abs(diag["kl_q_p"] - kl) < TOL and abs(diag["kl_q_p_max"] - kl) < TOL
    lp = np.log(np.array([0.9, 0.05, 0.05]))
    d = np.array([1.0, -0.5, -0.5])  # pushes towards the action p already likes: sup = -log 0.9
    with pytest.raises(ValueError, match="unreachable"):
        ob.kl_controlled_logits(lp, d, 0.2)


def test_exact_moments_match_production_loss_and_sampling(pairs):
    pair = pairs["tab4"]
    b = ob.baseline_values(pair, "vq_err", eps=0.5)
    for est in (ob.PG, ob.SC, ob.tis(2.0), ob.tis(2.0, True), ob.IS, ob.IS_SC):
        mean, _ = ob.update_moments(pair, est, b)
        assert np.abs(ob.population_loss_gradient(pair, est, b) - mean).max() < 1e-12
    # enumeration (incl. analytic reward-noise variance) vs iid sampling of the same production updates
    g = np.random.default_rng(0)
    for est in (ob.SC, ob.tis(2.0, True), ob.acer(2.0)):
        mean, cov = ob.update_moments(pair, est, b)
        U = ob.sample_updates(pair, est, b, 0.0, 200_000, g)
        se = U.std(0, ddof=1) / math.sqrt(len(U))
        assert np.all(np.abs(U.mean(0) - mean) < 5 * se + 1e-15)
        sq = ((U - mean) ** 2).sum(1)
        assert abs(sq.mean() - np.trace(cov)) < 5 * sq.std(ddof=1) / math.sqrt(len(U))


# ----------------------------------------------------------------------------
# section 11 rows
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["tabular", "shared_linear"])
def test_full_support_p_equals_q(kind):
    pair = ob.random_pair(4, 8, 0.0, seed=6, param_kind=kind, sigma_r=0.5)
    assert np.abs(pair.m_w(ob.PG)).max() < TOL          # exact centre E_p[z] = 0
    assert np.abs(pair.S(ob.SC) - pair.S(ob.PG)).max() < TOL
    for b in _all_baselines(pair).values():
        U = ob.per_sample_updates(pair, ob.PG, b)
        for est in [ob.SC] + [ob.tis(c, sc) for c in CAPS for sc in (False, True)]:
            assert np.abs(ob.per_sample_updates(pair, est, b) - U).max() < TOL
        means = [ob.update_moments(pair, e, b)[0] for e in (ob.PG, ob.SC, ob.tis(2.0), ob.tis(2.0, True))]
        assert max(np.abs(m - means[0]).max() for m in means) < TOL
        assert np.abs(means[0] - pair.g_star).max() < TOL  # on-policy PG with any context baseline is unbiased


def test_exact_is_and_is_sc_identical(pairs):
    for pair in pairs.values():
        assert np.abs(pair.m_w(ob.IS)).max() < TOL      # m_rho = E_p[z] = 0
        for off in (0.0, 10.0):
            for b in _all_baselines(pair, off).values():
                U = ob.per_sample_updates(pair, ob.IS, b, off)
                assert np.abs(ob.per_sample_updates(pair, ob.IS_SC, b, off) - U).max() < 1e-9
                assert np.abs(ob.update_moments(pair, ob.IS, b, off)[0] - pair.g_star).max() < TOL


def test_constant_reward_expected_sc_zero_single_sample_not(pairs):
    for key in ("tab1", "tab4", "shared4"):
        base = pairs[key]
        pair = ob.FrozenPair(ob.Bandit(np.full_like(base.bandit.r, 3.0)), base.param, base.theta, base.logq)
        zero = np.zeros(pair.bandit.n_contexts)
        for est in (ob.SC, *(ob.tis(c, True) for c in CAPS), ob.IS_SC):
            mean, _ = ob.update_moments(pair, est, zero)
            assert np.abs(mean).max() < 1e-12
            assert np.linalg.norm(ob.per_sample_updates(pair, est, zero), axis=-1).max() > 1e-2
        # without centering the constant reward drifts the update: 3 * m_1 != 0 when p != q
        assert np.linalg.norm(ob.update_moments(pair, ob.PG, zero)[0]) > 1e-2
        # g* = 0 here: cosine and relative bias are undefined (NaN), never an epsilon-made angle
        rec = ob.analyze(pair, ob.PG, "none")
        assert math.isnan(rec["cosine"]) and math.isnan(rec["rel_bias"])


def test_baseline_offset_expected_sc_invariant_variance_not(pairs):
    for pair in pairs.values():
        zero = np.zeros(pair.bandit.n_contexts)
        for est in (ob.SC, ob.tis(2.0, True), ob.tis(5.0, True)):
            m0, c0 = ob.update_moments(pair, est, zero, 0.0)
            for off in (1.0, -1.0, 10.0, -10.0):
                m, c = ob.update_moments(pair, est, zero, off)
                assert np.abs(m - m0).max() < 1e-12 * max(1.0, abs(off))
            assert np.trace(ob.update_moments(pair, est, zero, 10.0)[1]) > 1.5 * np.trace(c0)
        # the uncentered PG mean does move with the offset (drift = offset x m_1)
        m_pg0, _ = ob.update_moments(pair, ob.PG, zero, 0.0)
        m_pg, _ = ob.update_moments(pair, ob.PG, zero, 10.0)
        assert np.abs(m_pg - m_pg0 - 10.0 * np.einsum("c,cp->p", pair.d, pair.m_w(ob.PG))).max() < 1e-12


@pytest.mark.parametrize("weight,cap", [("none", 2.0), ("tis", 1.0), ("tis", 2.0), ("tis", 5.0), ("is", 2.0)])
def test_conditional_baseline_identity(pairs, weight, cap):
    for pair in pairs.values():
        for off in (0.0, -10.0):
            for b in _all_baselines(pair, off).values():
                dec = ob.conditional_baseline_decomposition(pair, weight, cap, b, off)
                assert dec["decomposition_error"] < TOL
                assert dec["centered_minus_cov_error"] < TOL


def test_weighted_sc_uses_expected_weighted_score(pairs):
    pair = pairs["tab4"]
    for cap in (1.0, 2.0, 5.0):
        est = ob.tis(cap, True)
        w = pair.weights(est)
        m_w = pair.m_w(est)
        m_1 = pair.m_w(ob.PG)
        expect = w[..., None] * pair.Z - m_w[:, None, :]
        assert np.abs(pair.S(est) - expect).max() < TOL
        wrong = w[..., None] * (pair.Z - m_1[:, None, :])             # sampled w x bare-centred score
        assert np.abs(pair.S(est) - wrong).max() > 1e-3
        # with a constant reward the correct centre has zero mean, the wrong one does not
        qd = pair.d[:, None] * pair.q
        assert np.abs(np.einsum("ca,cap->p", qd, pair.S(est))).max() < 1e-12
        assert np.linalg.norm(np.einsum("ca,cap->p", qd, wrong)) > 1e-3


def test_common_context_sample_mean_redundancy(pairs):
    pair = pairs["tab1"]
    r, q = pair.bandit.r[0], pair.q[0]
    for est in (ob.PG, ob.tis(2.0)):
        S = pair.S(est)[0]
        center = pair.m_w(ob.PG)[0] + 0.37  # any common vector
        for n in (2, 8, 32):
            red = ob.group_center_redundancy(r, q, S, center, n, sigma_r=0.5, n_groups=64, seed=n)
            assert red["mean"] < 1e-12 and red["loo"] < 1e-12
            assert red["external_vq"] > 1e-6       # an external baseline does not cancel a common centre
    # and SC vs PG with the own-group mean: identical group updates
    g1 = ob.group_updates_sampled(r, q, pair.S(ob.PG)[0], 8, "mean", 0.5, 64, np.random.default_rng(1))
    g2 = ob.group_updates_sampled(r, q, pair.S(ob.SC)[0], 8, "mean", 0.5, 64, np.random.default_rng(1))
    assert np.abs(g1 - g2).max() < 1e-12


def test_same_batch_covariance_shrinkage_loo_and_n1_boundary(pairs):
    pair = ob.random_pair(1, 3, 0.1, seed=7, sigma_r=0.5)
    r, q = pair.bandit.r[0], pair.q[0]
    for est in (ob.PG, ob.tis(2.0)):
        S = pair.S(est)[0]
        target = ob.group_target(r, q, S)
        # with the exact context baseline the population expected update is exactly the covariance target
        assert np.abs(ob.update_moments(pair, est, pair.vq())[0] - target).max() < TOL
        for n in (1, 2, 3, 8, 32):
            res = ob.group_gradient_exact(r, q, S, n, "mean", sigma_r=0.5)
            assert abs(res["prob_mass"] - 1.0) < 1e-12
            assert np.abs(res["mean"] - (n - 1) / n * target).max() < TOL
            if n == 1:
                assert np.abs(res["mean"]).max() == 0.0 and np.abs(res["cov"]).max() == 0.0
                for kind in ("loo", "corrected"):
                    with pytest.raises(ValueError, match="undefined"):
                        ob.group_gradient_exact(r, q, S, n, kind)
                    with pytest.raises(ValueError, match="undefined"):
                        ob.group_gradient_mc(r, q, S, n, kind)
                continue
            loo = ob.group_gradient_exact(r, q, S, n, "loo", sigma_r=0.5)
            cor = ob.group_gradient_exact(r, q, S, n, "corrected", sigma_r=0.5)
            assert np.abs(loo["mean"] - target).max() < TOL
            assert np.abs(cor["mean"] - target).max() < TOL
            assert np.abs(loo["cov"] - cor["cov"]).max() < TOL   # n/(n-1) x mean == LOO sample by sample
    with pytest.raises(ValueError, match="compositions"):
        ob.group_gradient_exact(np.zeros(8), np.full(8, 1 / 8), np.ones((8, 3)), 32, "mean", max_compositions=1000)


def test_group_exact_moments_match_sampling():
    pair = ob.random_pair(1, 3, 0.1, seed=8, sigma_r=0.5)
    r, q, S = pair.bandit.r[0], pair.q[0], pair.S(ob.tis(2.0))[0]
    for kind in ("mean", "loo"):
        ex = ob.group_gradient_exact(r, q, S, 8, kind, sigma_r=0.5)
        U = ob.group_updates_sampled(r, q, S, 8, kind, 0.5, 200_000, np.random.default_rng(9))
        se = U.std(0, ddof=1) / math.sqrt(len(U))
        assert np.all(np.abs(U.mean(0) - ex["mean"]) < 5 * se)
        sq = ((U - ex["mean"]) ** 2).sum(1)
        assert abs(sq.mean() - np.trace(ex["cov"])) < 5 * sq.std(ddof=1) / math.sqrt(len(U))


def test_global_batch_mean_does_not_zero_context_advantage(pairs):
    pair = pairs["tab4"]
    n = 16
    res = ob.global_vs_context_centering(pair, n)
    assert abs(res["resid_weighted_mean"]) < 1e-12               # zero on average over contexts ...
    assert np.abs(res["resid_population"]).max() > 0.1           # ... but not per context
    assert res["drift_norm"] > 1e-3
    assert res["pg_global_minus_drift_minus_pg_context_err"] < TOL
    assert res["sc_global_minus_pg_context_err"] < TOL           # SC removes exactly the drift
    # finite batch mixing contexts: E[y_i - ybar | c_i = c] = ((n-1)/n)(V^q(c) - mu), checked by sampling
    g = np.random.default_rng(10)
    B = 100_000
    c = g.choice(4, size=(B, n), p=pair.d)
    cdf = np.cumsum(pair.q[c], -1)
    a = (cdf < g.random((B, n))[..., None]).sum(-1).clip(max=7)
    y = pair.bandit.r[c, a] + pair.bandit.sigma_r * g.standard_normal((B, n))
    adv = y - y.mean(1, keepdims=True)
    for k in range(4):
        x = adv[c == k]
        assert abs(x.mean() - res["resid_batch"][k]) < 5 * x.std(ddof=1) / math.sqrt(len(x))


def test_three_action_counterexample_published_and_reference():
    ce = ob.three_action_counterexample()
    assert abs(ce["dot"] - (-0.05005792)) < 1e-8
    assert abs(ce["cosine"] - (-0.40783014)) < 1e-8
    assert abs(ce["J_before"] - 1.48) < 1e-12
    assert abs(ce["J_after_sc_step"] - 1.47994994) < 1e-8 and ce["J_after_sc_step"] < ce["J_before"]
    assert ce["closed_form_error"] < TOL and ce["loss_gradient_error"] < TOL
    spec = importlib.util.spec_from_file_location("oracle_checks", ROOT / "reference" / "oracle_checks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ref = mod.three_action_counterexample()
    assert np.abs(np.asarray(ref["g_true"]) - ce["g_true"]).max() < 1e-12
    assert np.abs(np.asarray(ref["g_sc"]) - ce["g_sc"]).max() < 1e-12
    for k_ref, k in (("dot", "dot"), ("cosine", "cosine"), ("J_after_sc_step_0.001", "J_after_sc_step"),
                     ("npg_inner_product", "npg_inner_product")):
        assert abs(ref[k_ref] - ce[k]) < 1e-12


def test_exact_npg_limited_identity():
    ce = ob.three_action_counterexample()
    assert abs(ce["var_q_r"] - 0.2696) < TOL and ce["npg_identity_error"] < TOL
    assert ce["J_after_npg_sc_step"] > ce["J_before"]       # NPG preconditioning restores local ascent here
    for seed in (0, 1, 2):
        res = ob.npg_inner_product(ob.random_pair(4, 8, 0.5, seed=seed))   # tabular, multi-context
        assert res["error"] < TOL and res["inner"] > 0
    # shared parameters: no longer an identity (documented limitation, not a general guarantee)
    res = ob.npg_inner_product(ob.random_pair(4, 8, 0.5, seed=0, param_kind="shared_linear"))
    assert res["error"] > 1e-3


def test_acer_truncation_correction_component(pairs):
    for pair in pairs.values():
        for b in _all_baselines(pair).values():
            m_is = ob.update_moments(pair, ob.IS, b)[0]
            for cap in (1.0, 2.0, 5.0):
                assert np.abs(ob.update_moments(pair, ob.acer(cap), b)[0] - m_is).max() < TOL
    # support gap: q(a) = 0 for an action p likes.  IS misses it (and says so); the ACER component, which
    # uses oracle Q for every action, still recovers g*.
    bandit = ob.random_bandit(1, 4, seed=11)
    param, theta = ob.make_param("tabular", 1, 4, seed=11)
    with np.errstate(divide="ignore"):
        logq = np.log(np.array([[0.5, 0.3, 0.2, 0.0]]))   # explicit -inf, no epsilon
    pair = ob.FrozenPair(bandit, param, theta, logq)
    diag = ob.ratio_diagnostics(pair)
    assert abs(diag["support_gap"] - pair.p[0, 3]) < 1e-15 and diag["support_gap"] > 0
    zero = np.zeros(1)
    assert np.linalg.norm(ob.update_moments(pair, ob.IS, zero)[0] - pair.g_star) > 1e-3
    assert np.abs(ob.update_moments(pair, ob.acer(2.0), zero)[0] - pair.g_star).max() < TOL
    # the production estimator refuses a sampled zero-probability behavior action instead of patching it
    with torch.no_grad():
        logp = ob.log_policy(param, theta)
    with pytest.raises(SupportError):
        categorical_actor_terms(logp, torch.as_tensor(logq), torch.tensor([3]), "is")


def test_optimizer_one_step_matched_kl_and_shared_state():
    pair = ob.counterexample_pair()
    cfg = ob.StepConfig()
    recs = ob.one_step_comparison(pair, [ob.PG, ob.SC, ob.IS], "none", cfg=cfg, seed=0)
    assert len(recs) == 3 * len(ob.OPTIMIZERS)
    for r in recs:
        assert r["frozen_state_unchanged"]
        if np.isfinite(r["kl_step_scale"]):
            fam = {"pg": ob.PG, "sc": ob.SC, "is": ob.IS}[r["family"]]
            b = np.zeros(1)
            ghat = ob.update_moments(pair, fam, b)[0]
            state = ob.adam_warmup_state(pair, b, 0.0, cfg, 0)
            delta = ob.optimizer_steps(pair, ghat, cfg, state)[r["optimizer"]]
            u = delta / np.linalg.norm(delta)
            assert abs(ob.kl_after_step(pair, r["kl_step_scale"] * u) - cfg.kl_target) < 1e-12
    by = {(r["family"], r["optimizer"]): r for r in recs}
    assert by[("sc", "raw")]["raw_grad_dot"] < 0 and by[("sc", "raw")]["kl_step_dJ"] < 0
    assert by[("sc", "npg")]["kl_step_dJ"] > 0
    # SGD and the normalized raw step share the direction, so their matched-KL J changes coincide
    assert abs(by[("sc", "sgd")]["kl_step_dJ"] - by[("sc", "raw")]["kl_step_dJ"]) < 1e-12
    # Adam's zero-state first step is lr * g / (|g| + eps) elementwise (bias correction cancels)
    g = ob.update_moments(pair, ob.SC, np.zeros(1))[0]
    delta = ob.optimizer_steps(pair, g, cfg, ob.adam_warmup_state(pair, np.zeros(1), 0.0, cfg))["adam_zero_state"]
    assert np.abs(delta - cfg.adam_lr * g / (np.abs(g) + cfg.adam_eps)).max() < 1e-12


def test_bandit_suite_smoke(tmp_path):
    cfg = {"n_actions": [3, 8], "kls": [0.0, 0.1], "caps": [2.0, ".inf"], "offsets": [0.0, 10.0],
           "group_sizes": [1, 2, 8], "n_contexts": [1, 3], "baseline_errors": [0.0, 1.0], "reward_noise": [0.0, 1.0],
           "group_mc_groups": 2000, "optimizers": list(ob.OPTIMIZERS)}
    res = ob.bandit_suite(tmp_path, cfg)
    assert res["checks"] and all(v is True for v in res["checks"].values()), res["checks"]
    for name in ("bias_variance_frontier", "critic_error_x_mismatch", "optimizer_one_step", "group_baselines"):
        assert (tmp_path / f"{name}.png").stat().st_size > 10_000
    assert (tmp_path / "results.json").exists()
    assert any(r["status"] == "undefined" for r in res["group_baselines"] if r.get("kind") in ("loo", "corrected"))
