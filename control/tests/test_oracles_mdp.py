"""Finite-MDP DP oracle tests (PROPOSAL.md 11: MDP true gradient, state/action corrections, support failure).

Exact float64 identities use 1e-10 (scaled by max(1, ||g_*||)); Monte Carlo checks use
5 standard errors per coordinate with fixed seeds.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from sc_rl.oracles_mdp import (BASELINES, DECOMP_COMPONENTS, ORACLE_ESTIMATORS, POLICY_KINDS, TRAINER_ESTIMATORS,
                               ForkMDP, SoftmaxPolicy, _seed, action_measure, autograd_policy_gradient, bandit_mdp,
                               baseline_drift, baseline_table, bias_decomposition, build_mdp, center,
                               dynamic_programming, expected_gradient, finite_difference_gradient, fork_behavior,
                               kl_controlled_behavior, kl_direction, kl_rows, literal_expected_gradient,
                               make_estimator, make_pair, mc_gradient_samples, mc_summary, mdp_suite, objective,
                               oracle_corrections, read_records, simulate_episodes, support_failure_pair,
                               target_gradient, targets)

TOL = 1e-10


def _pair(mdp_kind="random", S=4, H=8, policy="tabular", kl=0.1, seed=0):
    mdp = build_mdp(mdp_kind, S, 3, H, 0.99, seed)
    pol = SoftmaxPolicy(policy, S, 3, H, seed=seed + 11)
    theta = pol.theta0
    q, _, _ = kl_controlled_behavior(pol.logits(theta).detach().numpy(), kl, kl_direction(S, 3, seed + 5))
    return make_pair(mdp, pol, theta, q)


def _tol(pair):
    return TOL * max(1.0, float(np.linalg.norm(targets(pair)["g_star"])))


def _all_baselines(pair):
    return {b: baseline_table(pair, b, seed=3) for b in BASELINES}


# ----------------------------------------------------------------------------
# MDP true gradient
# ----------------------------------------------------------------------------


def test_dp_tables_are_consistent():
    pr = _pair("fork", S=8, H=8, policy="mlp", kl=0.1)
    mdp = pr.mdp
    assert np.abs(pr.dp.sum(-1) - 1.0).max() < 1e-12 and np.abs(pr.dq.sum(-1) - 1.0).max() < 1e-12
    J_occ = float((mdp.disc[:, None, None] * pr.dp[:, :, None] * pr.p * mdp.R).sum())
    assert abs(J_occ - pr.Jp) < TOL
    # Bellman: Q_t = R_t + gamma P_t V_{t+1}, V_H = 0
    assert np.abs(pr.Vp[-1]).max() == 0.0
    assert np.abs(pr.Qp - (mdp.R + mdp.gamma * np.einsum("tsax,tx->tsa", mdp.P, pr.Vp[1:]))).max() < TOL


@pytest.mark.parametrize("mdp_kind", ["fork", "random"])
@pytest.mark.parametrize("policy", POLICY_KINDS)
def test_autograd_matches_finite_difference(mdp_kind, policy):
    pr = _pair(mdp_kind, S=4, H=8, policy=policy)
    ag = autograd_policy_gradient(pr.mdp, pr.policy, pr.theta)
    rng = np.random.default_rng(0)
    coords = np.arange(pr.n_params) if pr.n_params <= 40 else np.sort(rng.choice(pr.n_params, 24, replace=False))
    fd = finite_difference_gradient(pr.mdp, pr.policy, pr.theta, coords, h=1e-6)
    assert np.abs(fd - ag[coords]).max() <= 1e-7 + 1e-6 * np.abs(ag).max()


@pytest.mark.parametrize("H", [1, 8, 32])
@pytest.mark.parametrize("policy", POLICY_KINDS)
def test_g_star_equals_grad_J(H, policy):
    for kind in ("fork", "random"):
        pr = _pair(kind, S=4, H=H, policy=policy, kl=0.5)
        ag = autograd_policy_gradient(pr.mdp, pr.policy, pr.theta)
        assert np.abs(targets(pr)["g_star"] - ag).max() < _tol(pr)


def test_time_conditioned_policy_uses_time_to_go():
    pol = SoftmaxPolicy("linear_t", 4, 3, 8, seed=1)
    z = pol.scores(pol.theta0)
    assert z.shape == (8, 4, 3, pol.n_params)
    lp = pol.log_probs(pol.theta0)
    assert not torch.allclose(lp[0], lp[-1])
    assert SoftmaxPolicy("linear", 6, 3, 8).features.shape[1] < 6  # shared features, k < S


# ----------------------------------------------------------------------------
# Estimator expectations and the three targets
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("policy", ["tabular", "mlp_t"])
def test_p_equals_q_all_estimators_coincide(policy):
    pr = _pair("fork", S=8, H=8, policy=policy, kl=0.0)
    assert np.abs(pr.p - pr.q).max() < 1e-15
    tg = targets(pr)
    tol = _tol(pr)
    for k in ("g_dq_Qp", "g_dq_Qq"):
        assert np.abs(tg[k] - tg["g_star"]).max() < tol
    bl = _all_baselines(pr)
    for name in TRAINER_ESTIMATORS + ORACLE_ESTIMATORS:
        for b in bl.values():
            assert np.abs(expected_gradient(pr, make_estimator(name), b) - tg["g_star"]).max() < tol, name
    assert np.abs(center(pr, "none")).max() < 1e-12  # m_1 = E_p[z] = 0 when q = p


def test_exact_is_sc_equals_is_and_corrects_only_the_action_part():
    pr = _pair("random", S=4, H=8, policy="mlp", kl=0.5)
    tol = _tol(pr)
    assert np.abs(center(pr, "is")).max() < 1e-12  # m_rho = sum_a p z = 0 with full support
    tg = targets(pr)
    for b in _all_baselines(pr).values():
        e_is = expected_gradient(pr, make_estimator("is"), b)
        assert np.abs(expected_gradient(pr, make_estimator("is_sc"), b) - e_is).max() < tol
        dec = bias_decomposition(pr, make_estimator("is"), b, tg)
        assert np.abs(dec["action"]).max() < tol and np.abs(dec["drift"]).max() < tol  # m_rho = 0
        assert np.abs(dec["bias_g_dq_Qq"]).max() < tol  # unbiased only for g_{dq,Qq}
        assert np.linalg.norm(dec["occupancy"]) > 1e-3 and np.linalg.norm(dec["return"]) > 1e-3
        assert np.linalg.norm(dec["total"]) > 1e-3  # NOT unbiased for g_*


def test_sc_removes_exactly_the_baseline_drift():
    pr = _pair("fork", S=8, H=8, policy="linear", kl=0.1)
    tol = _tol(pr)
    bl = _all_baselines(pr)
    b0 = bl["none"]
    # SC from the literal formula sum q w (Q - b) z - (V^q - b) m_w, with b actually used
    lit0 = {n: literal_expected_gradient(pr, make_estimator(n), b0) for n in ("sc", "tis_sc", "is_sc")}
    for b in bl.values():
        for n, ref in lit0.items():
            lit = literal_expected_gradient(pr, make_estimator(n), b)
            assert np.abs(lit - ref).max() < tol                                          # baseline invariant
            assert np.abs(lit - expected_gradient(pr, make_estimator(n), b)).max() < tol  # = closed form
        for w, name in (("none", "pg"), ("tis", "tis")):
            ref = lit0["sc" if w == "none" else "tis_sc"]
            diff = expected_gradient(pr, make_estimator(name), b) - ref
            assert np.abs(diff - baseline_drift(pr, w, b)).max() < tol
    # an exact V^q baseline already removes the same term
    assert np.abs(expected_gradient(pr, make_estimator("pg"), bl["vq"]) - lit0["sc"]).max() < tol
    assert np.abs(expected_gradient(pr, make_estimator("tis"), bl["vq"]) - lit0["tis_sc"]).max() < tol
    assert np.linalg.norm(baseline_drift(pr, "none", b0)) > 1e-3


def test_bias_decomposition_closes_for_every_estimator():
    pr = _pair("random", S=8, H=32, policy="mlp_t", kl=0.1)
    tol = _tol(pr)
    tg = targets(pr)
    for name in TRAINER_ESTIMATORS + ORACLE_ESTIMATORS:
        for b in _all_baselines(pr).values():
            dec = bias_decomposition(pr, make_estimator(name), b, tg)
            assert dec["closure_error"] < tol
            # exact sum identity: E - g_* = action + occupancy + return + drift
            assert np.abs(sum(dec[k] for k in DECOMP_COMPONENTS) - (dec["expected"] - tg["g_star"])).max() < tol
            if name in TRAINER_ESTIMATORS:  # all trainer estimators see d^q: same occupancy term
                assert np.abs(dec["occupancy"] - (tg["g_dq_Qp"] - tg["g_star"])).max() < tol
            if make_estimator(name).sc:
                assert np.abs(dec["drift"]).max() == 0.0


def _reviewer_pair():
    """fork.S4.H128.tabular.kl0.5 exactly as mdp_suite builds it (review example)."""
    S, A, H = 4, 3, 128
    mdp = build_mdp("fork", S, A, H, 0.99, _seed(0, "mdp", "fork", S))
    pol = SoftmaxPolicy("tabular", S, A, H, seed=_seed(0, "policy", "tabular", S))
    q, _, _ = kl_controlled_behavior(pol.logits(pol.theta0).detach().numpy(), 0.5,
                                     kl_direction(S, A, _seed(0, "kl_dir", "fork", S)))
    return make_pair(mdp, pol, pol.theta0, q)


@pytest.mark.parametrize("which", ["review", "random_mlp_t"])
def test_decomposition_uncentered_vq_equals_sc_componentwise(which):
    pr = _reviewer_pair() if which == "review" else _pair("random", S=8, H=32, policy="mlp_t", kl=0.5)
    tol = _tol(pr)
    tg = targets(pr)
    bl = _all_baselines(pr)
    for u, s in (("pg", "sc"), ("tis", "tis_sc")):
        eu, es = make_estimator(u), make_estimator(s)
        ds = bias_decomposition(pr, es, bl["vq"], tg)
        for bname, b in bl.items():
            du = bias_decomposition(pr, eu, b, tg)
            # action / occupancy / return are shared by the pair for every baseline; only drift differs
            for k in ("action", "occupancy", "return"):
                assert np.abs(du[k] - ds[k]).max() < tol, (u, bname, k)
            assert np.abs(du["drift"] - baseline_drift(pr, eu.weight, b)).max() < tol
            assert np.abs(du["total"] - ds["total"] - du["drift"]).max() < tol
        du = bias_decomposition(pr, eu, bl["vq"], tg)
        for k in DECOMP_COMPONENTS + ("total",):  # b = V^q: identical component by component
            assert np.abs(du[k] - ds[k]).max() < tol, (u, k)
        assert np.linalg.norm(bias_decomposition(pr, eu, bl["none"], tg)["drift"]) > 1e-3
    if which == "review":
        # the review numbers: ||total|| / ||g_*|| = 3.299 for both PG(V^q) and SC; action, return O(1), not O(100)
        gs = np.linalg.norm(tg["g_star"])
        du = bias_decomposition(pr, make_estimator("pg"), bl["vq"], tg)
        assert abs(np.linalg.norm(du["total"]) / gs - 3.299) < 1e-3
        assert np.linalg.norm(du["action"]) / gs < 5 and np.linalg.norm(du["return"]) / gs < 5


def test_decomposition_components_match_direct_formulas():
    """action = sum D [sum q w (Q^p - V_{Q^p}) z - sum p Q^p z], return = sum D q w [(Q^q - V^q) - (Q^p - V_{Q^p})] z;
    the fixed-b split would instead put sum d^q (V_{Q^p} - b) m_w into action."""
    pr = _pair("fork", S=8, H=32, policy="mlp_t", kl=0.5)
    tol = _tol(pr)
    tg = targets(pr)
    Vqp = (pr.q * pr.Qp).sum(-1)
    z = np.broadcast_to(pr.z, pr.p.shape + pr.z.shape[-1:])  # [H, S, A, D]
    Dw = (pr.disc[:, None] * pr.dq)[:, :, None]
    for name in TRAINER_ESTIMATORS:
        est = make_estimator(name)
        nu = action_measure(pr.p, pr.q, est.weight, est.cap)
        act = np.einsum("tsa,tsad->d", Dw * nu * (pr.Qp - Vqp[..., None]), z) - target_gradient(pr, pr.dq, pr.Qp)
        ret = np.einsum("tsa,tsad->d", Dw * nu * ((pr.Qq - pr.Vq[:-1, :, None]) - (pr.Qp - Vqp[..., None])), z)
        for b in _all_baselines(pr).values():
            dec = bias_decomposition(pr, est, b, tg)
            assert np.abs(dec["action"] - act).max() < tol, name
            assert np.abs(dec["return"] - ret).max() < tol, name
            if not est.sc:  # what the fixed-b counterfactual F(d^q, Q^p, b) - T would have reported as action
                fixed_b = expected_gradient(pr, est, b, Q=pr.Qp) - target_gradient(pr, pr.dq, pr.Qp)
                assert np.abs(fixed_b - dec["action"] - baseline_drift(pr, est.weight, b, V=Vqp)).max() < tol


@pytest.mark.parametrize("policy", ["tabular", "mlp"])
def test_oracle_corrections_recover_their_targets(policy):
    pr = _pair("fork", S=8, H=8, policy=policy, kl=0.5)
    tol = _tol(pr)
    rows = {r["correction"]: r for r in oracle_corrections(pr)}
    assert all(r["full_support"] for r in rows.values())
    for r in rows.values():
        if r["claimed_target"]:
            assert r["claimed_error"] < tol, r["correction"]
    # action IS alone is not g_*; occupancy without action IS recovers no named target
    assert rows["action IS"]["errors"]["g_star"] > 1e-3
    assert min(rows["occupancy + oracle Q^p, no action IS"]["errors"].values()) > 1e-4
    assert rows["behavior PG (no correction)"]["errors"]["g_star"] > 1e-3


# ----------------------------------------------------------------------------
# Monte Carlo confirmation of the exact expectations
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("mdp_kind,policy", [("random", "tabular"), ("fork", "mlp_t")])
def test_mc_simulation_matches_exact_expectation(mdp_kind, policy):
    pr = _pair(mdp_kind, S=4, H=8, policy=policy, kl=0.05, seed=2)
    bl = {b: baseline_table(pr, b, seed=3) for b in ("none", "vq_err")}
    ests = [make_estimator(e) for e in TRAINER_ESTIMATORS + ORACLE_ESTIMATORS]
    samples = mc_gradient_samples(pr, ests, bl, batch_size=8, n_batches=3000, rng=np.random.default_rng(11))
    rows = mc_summary(pr, samples, ests, bl)
    assert len(rows) == len(ests) * len(bl)
    for r in rows:
        assert r["max_abs_z"] < 5.0, (r["estimator"], r["baseline"], r["max_abs_z"])
        assert r["zero_se_max_dev"] < 1e-12
        assert r["variance"] > 0
        assert math.isclose(r["mse_g_star"], r["bias_g_star"] ** 2 + r["variance"], rel_tol=1e-12)


@pytest.mark.parametrize("high_visit", [0.4, 0.0])
def test_mc_estimators_equal_core_trainer_loss_gradient(high_visit):
    """Per-batch MC estimate / Z_H == -grad of the MC trainer's loss built from estimators.categorical_actor_terms."""
    from sc_rl.estimators import categorical_actor_terms

    m = ForkMDP(4, 8, 0.99, 0)
    pol = SoftmaxPolicy("mlp_t", 4, 3, 8, seed=1)
    theta = pol.theta0
    p = pol.log_probs(theta).exp().detach().numpy()
    q = fork_behavior(m, p, high_visit)  # high_visit = 0: q has exact zeros (logq = -inf there)
    pr = make_pair(m, pol, theta, q)
    B = 6
    logs = simulate_episodes(m, q, B, np.random.default_rng(3))
    b = baseline_table(pr, "vq_err", seed=1)
    ests = [make_estimator(e) for e in TRAINER_ESTIMATORS]
    mc = mc_gradient_samples(pr, ests, {"vq_err": b}, B, 1, None, logs=logs)
    st, ac = logs["states"], logs["actions"]
    tt = np.broadcast_to(np.arange(m.H), st.shape)
    G = np.zeros_like(logs["rewards"])
    acc = np.zeros(B)
    for t in range(m.H - 1, -1, -1):
        acc = logs["rewards"][:, t] + m.gamma * acc
        G[:, t] = acc
    coef = torch.as_tensor((m.disc[None] * (G - b[tt, st]) / (B * m.Z_H)).ravel())
    with np.errstate(divide="ignore"):
        logq = torch.as_tensor(np.log(q[tt, st]).reshape(-1, 3))
    acts = torch.as_tensor(ac.ravel())
    for est in ests:
        th = theta.clone().requires_grad_(True)
        logp = pol.log_probs(th)[torch.as_tensor(tt.ravel()), torch.as_tensor(st.ravel())]
        terms = categorical_actor_terms(logp, logq, acts, est.weight, est.sc, est.cap)
        loss = -(coef * terms.surrogate).sum()
        (g,) = torch.autograd.grad(loss, th)
        assert np.abs(-g.numpy() - mc[f"{est.name}|vq_err"][0] / m.Z_H).max() < 1e-12, est.name


def test_simulator_never_samples_zero_probability_actions():
    m = ForkMDP(4, 8, 0.99, 0)
    pol = SoftmaxPolicy("tabular", 4, 3, 8, seed=1)
    p = pol.log_probs(pol.theta0).exp().detach().numpy()
    q = fork_behavior(m, p, 0.0)
    logs = simulate_episodes(m, q, 4000, np.random.default_rng(0))
    at_root = logs["states"] == m.root
    assert at_root.any() and not (logs["actions"][at_root] == ForkMDP.HIGH).any()
    assert not np.isin(logs["states"], m.high_states).any()


# ----------------------------------------------------------------------------
# Support failure, bandit limit, behavior controls
# ----------------------------------------------------------------------------


def test_support_failure_pair_is_not_identifiable_from_logs():
    res = support_failure_pair(n_states=4, horizon=8, seed=0)
    assert res["simulated_logs_identical"]
    assert res["max_abs_diff_P_on_q_support"] == 0.0 and res["max_abs_diff_R_on_q_support"] == 0.0
    assert res["max_abs_diff_R_off_q_support"] > 0.0 and res["dq_max_abs_diff"] == 0.0
    assert res["logged_estimator_max_abs_diff"] <= 1e-12
    assert res["g_star_diff_norm"] > 1e-3
    gaps = res["support_gap"]
    assert gaps["action_gap_dq"] > 0 and gaps["action_gap_dp"] > 0 and gaps["state_gap"] > 0
    assert not res["occupancy_oracle"]["defined_everywhere"]
    assert res["occupancy_oracle"]["error_vs_g_star_a"] > 1e-3  # the gap is exposed, not patched
    assert res["identifiable_from_logs"] is False
    json.dumps(res, default=lambda x: x.tolist())


def test_h1_reduces_to_bandit_counterexample():
    """H = 1, one context: g_* and E[SC] equal the published three-action bandit values."""
    r = np.array([0.0, 1.0, 2.0])
    p = np.array([0.01, 0.50, 0.49])
    q = np.array([0.49, 0.50, 0.01])
    mdp = bandit_mdp(r)
    pol = SoftmaxPolicy("tabular", 1, 3, 1)
    theta = torch.as_tensor(np.log(p), dtype=torch.float64)
    pr = make_pair(mdp, pol, theta, q[None])
    tg = targets(pr)
    zero = np.zeros((1, 1))
    g_sc = expected_gradient(pr, make_estimator("sc"), zero)
    assert np.abs(tg["g_star"] - np.array([-0.0148, -0.24, 0.2548])).max() < 1e-12
    assert np.abs(g_sc - np.array([-0.2548, 0.24, 0.0148])).max() < 1e-12
    assert np.abs(tg["g_dq_Qq"] - tg["g_star"]).max() < 1e-15 and np.abs(tg["g_dq_Qp"] - tg["g_star"]).max() < 1e-15
    dot = float(tg["g_star"] @ g_sc)
    cos = dot / (np.linalg.norm(tg["g_star"]) * np.linalg.norm(g_sc))
    assert abs(dot - (-0.05005792)) < 1e-8 and abs(cos - (-0.40783014)) < 1e-8
    with torch.no_grad():
        j1 = float(objective(mdp, pol, theta + 1e-3 * torch.as_tensor(g_sc)))
    assert abs(pr.Jp - 1.48) < 1e-12 and abs(j1 - 1.47994994) < 1e-8
    # SC with any baseline is the same; only the action component is non-zero at H = 1
    for name in TRAINER_ESTIMATORS:
        dec = bias_decomposition(pr, make_estimator(name), zero, tg)
        assert np.abs(dec["occupancy"]).max() < 1e-15 and np.abs(dec["return"]).max() < 1e-15


def test_h1_fork_has_only_action_mismatch():
    pr = _pair("fork", S=4, H=1, policy="mlp", kl=0.5)
    tg = targets(pr)
    mdp = pr.mdp
    z = pr.z
    for name in TRAINER_ESTIMATORS:
        est = make_estimator(name)
        for b in _all_baselines(pr).values():
            dec = bias_decomposition(pr, est, b, tg)
            assert np.abs(dec["occupancy"]).max() < 1e-15 and np.abs(dec["return"]).max() < 1e-12
    # direct contextual-bandit formula for PG with no baseline
    direct = np.einsum("s,sa,sad->d", mdp.mu0, pr.q[0] * mdp.R[0], z)
    assert np.abs(expected_gradient(pr, make_estimator("pg"), np.zeros((1, 4))) - direct).max() < 1e-14


def test_kl_bisection_hits_targets():
    pol = SoftmaxPolicy("mlp_t", 8, 3, 8, seed=4)
    logits = pol.logits(pol.theta0).detach().numpy()
    d = kl_direction(8, 3, 9)
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    alphas = []
    for kl in (0.0, 0.001, 0.01, 0.1, 0.5):
        q, alpha, real = kl_controlled_behavior(logits, kl, d)
        assert abs(real - kl) <= 1e-9 * kl
        assert abs(float(kl_rows(q, p).mean()) - kl) <= 1e-9 * kl + 1e-15
        alphas.append(alpha)
    assert alphas[0] == 0.0 and all(a < b for a, b in zip(alphas, alphas[1:]))


def test_fork_behavior_controls_high_branch_visits():
    m = ForkMDP(8, 8, 0.99, 0)
    pol = SoftmaxPolicy("tabular", 8, 3, 8, seed=1)
    theta = pol.theta0
    p = pol.log_probs(theta).exp().detach().numpy()
    q = fork_behavior(m, p, 0.3)
    assert np.abs(q[:, 1:] - p[:, 1:]).max() == 0.0 and np.allclose(q.sum(-1), 1.0, atol=1e-15)
    pr = make_pair(m, pol, theta, q)
    assert abs(pr.dq[1, m.high_states].sum() - 0.3) < 1e-15
    lo, hi = make_pair(m, pol, theta, fork_behavior(m, p, 0.05)), make_pair(m, pol, theta, fork_behavior(m, p, 0.95))
    assert hi.dq[:, m.high_states].sum() > lo.dq[:, m.high_states].sum()


# ----------------------------------------------------------------------------
# Suite smoke
# ----------------------------------------------------------------------------


def test_mdp_suite_smoke(tmp_path):
    cfg = {"n_states": [4], "horizons": [1, 4], "selected_horizon": None, "policies": ["tabular", "mlp_t"],
           "selected_policies": ["tabular"], "kls": [0.0, 0.1], "fork_high_visit": [0.5],
           "fd": {"kl": 0.1, "max_horizon": 4, "coords": 4},
           "mc": {"policies": ["tabular"], "kls": [0.1], "horizon": 4, "n_batches": 300, "batch_size": 8}}
    res = mdp_suite(tmp_path, cfg)
    for f in ("mdp_oracles.json", "mdp_records.jsonl.gz", "mdp_support_failure.json", "bias_decomposition.png"):
        assert (tmp_path / f).stat().st_size > 0
    assert res["all_passed"], res["checks"]
    assert all(isinstance(v, bool) for v in res["checks"].values()) and res["findings"]
    assert len(read_records(tmp_path)) == res["n_records"] > 0
    assert json.loads((tmp_path / "mdp_oracles.json").read_text())["n_records"] == res["n_records"]
    json.dumps(res)
