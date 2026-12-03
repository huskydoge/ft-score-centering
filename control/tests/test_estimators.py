"""Scientific acceptance tests for the production estimators (PROPOSAL.md sections 2 and 11).

Exact identities run in float64 with tight absolute tolerances; Monte Carlo checks use explicit
statistical tolerances (a fixed number of standard errors) with fixed seeds.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy import integrate, stats

from sc_rl.estimators import (SupportError, categorical_actor_terms, categorical_entropy, categorical_kl, ess,
                              gaussian_actor_terms, gaussian_cross_entropy_center, gaussian_kl, gaussian_logprob,
                              importance_weight, masked_log_softmax, tanh_log_det_jacobian)
from sc_rl.policies import TanhGaussianActor
from sc_rl.rollouts import BehaviorPolicy, Snapshot

F64 = torch.float64
EXACT = 1e-10
N_SE = 5.0
METHODS = {"pg": ("none", False), "sc": ("none", True), "tis": ("tis", False), "tis_sc": ("tis", True)}


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------


def tiny_policy(obs_dim: int, n_out: int, seed: int) -> torch.nn.Module:
    """Shared-parameter float64 MLP, so the score of one state touches all states' parameters."""
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(obs_dim, 6), torch.nn.Tanh(), torch.nn.Linear(6, n_out)).double()


def flat_grad(scalar: torch.Tensor, params) -> torch.Tensor:
    gs = torch.autograd.grad(scalar, params, retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for g, p in zip(gs, params)])


def score_matrix(model, X: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Z[s, a] = grad_theta log p(a|s) for every state/action, by autograd (zeros on masked actions)."""
    params = list(model.parameters())
    logp = masked_log_softmax(model(X), valid)
    S, A = logp.shape
    Z = torch.zeros(S, A, sum(p.numel() for p in params), dtype=F64)
    for s in range(S):
        for a in range(A):
            if torch.isfinite(logp[s, a]):
                Z[s, a] = flat_grad(logp[s, a], params)
    return Z


def perturbed_logq(logits: torch.Tensor, scale: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.log_softmax(logits.detach() + scale * torch.randn(logits.shape, generator=g, dtype=F64), -1)


def enumerated_rows(S: int, A: int):
    """Every (state, action) pair once: turns sums over q into explicit expectations."""
    s_idx = torch.arange(S).repeat_interleave(A)
    a_idx = torch.arange(A).repeat(S)
    return s_idx, a_idx


def expected_grad(model, X, logq, coef_sa, weight_kind, use_sc, cap=2.0) -> torch.Tensor:
    """sum_s sum_a coef_sa[s, a] * grad surrogate(s, a) using the production estimator."""
    S, A = logq.shape
    s_idx, a_idx = enumerated_rows(S, A)
    logp = model(X)[s_idx].log_softmax(-1)
    terms = categorical_actor_terms(logp, logq[s_idx], a_idx, weight_kind, use_sc, cap)
    return flat_grad((coef_sa.flatten().detach() * terms.surrogate).sum(), list(model.parameters()))


@pytest.fixture
def cat_setup():
    """Five states, four actions, shared-parameter softmax policy and a mismatched behavior (KL ~ 0.3)."""
    S, A, D = 5, 4, 3
    g = torch.Generator().manual_seed(11)
    X = torch.randn(S, D, generator=g, dtype=F64)
    model = tiny_policy(D, A, seed=1)
    with torch.no_grad():
        model[2].weight.mul_(4.0)  # make p far from uniform
    logq = perturbed_logq(model(X), 1.5, seed=2)
    d = torch.softmax(torch.randn(S, generator=g, dtype=F64), 0)  # state distribution
    R = torch.randn(S, A, generator=g, dtype=F64)  # reward table
    return {"S": S, "A": A, "X": X, "model": model, "logq": logq, "d": d, "R": R}


# ----------------------------------------------------------------------------
# full-support p = q
# ----------------------------------------------------------------------------


def test_center_gradient_zero_at_p_equals_q_categorical(cat_setup):
    m, X = cat_setup["model"], cat_setup["X"]
    params = list(m.parameters())
    logp = m(X).log_softmax(-1)
    actions = torch.zeros(X.shape[0], dtype=torch.long)
    for kind in ("none", "tis"):
        terms = categorical_actor_terms(logp, logp.detach(), actions, kind, use_sc=True)
        g = flat_grad(terms.correction.sum(), params)
        assert g.abs().max() < EXACT
        assert terms.correction.abs().min() > 0.1  # the centre *value* is not zero, only its gradient


def test_four_matched_actors_identical_gradients_categorical(cat_setup):
    m = cat_setup["model"]
    params = list(m.parameters())
    g = torch.Generator().manual_seed(5)
    N = 64
    X = torch.randn(N, 3, generator=g, dtype=F64)
    logp = m(X).log_softmax(-1)
    logq = logp.detach().clone()
    actions = torch.multinomial(logq.exp(), 1, generator=g).squeeze(-1)
    coef = torch.randn(N, generator=g, dtype=F64)  # gamma^t A / (B Z_H), any detached values
    grads, losses = {}, {}
    for name, (kind, sc) in METHODS.items():
        terms = categorical_actor_terms(logp, logq, actions, kind, sc)
        assert torch.all(terms.weight == 1.0)  # rho = 1 exactly; TIS cap inactive
        loss = -(coef * terms.surrogate).sum()
        grads[name], losses[name] = flat_grad(loss, params), float(loss.detach())
    for name in ("sc", "tis", "tis_sc"):
        assert (grads[name] - grads["pg"]).abs().max() < EXACT
    assert grads["pg"].norm() > 1e-2
    # Different surrogate scalars, identical gradients (compare gradients, never loss values).
    assert abs(losses["sc"] - losses["pg"]) > 1e-3


def gaussian_setup(seed: int, d: int = 2, N: int = 48, mismatch: float = 0.0):
    g = torch.Generator().manual_seed(seed)
    net = tiny_policy(3, d, seed=seed)
    log_std = torch.nn.Parameter(torch.full((d,), -0.3, dtype=F64))
    X = torch.randn(N, 3, generator=g, dtype=F64)
    mu = net(X)
    ls = log_std.expand_as(mu)
    mu_q = mu.detach() + mismatch * torch.randn(N, d, generator=g, dtype=F64)
    ls_q = ls.detach() + 0.5 * mismatch * torch.randn(N, d, generator=g, dtype=F64)
    u = mu_q + ls_q.exp() * torch.randn(N, d, generator=g, dtype=F64)
    aux = torch.randn(N, 16, d, generator=g, dtype=F64)
    return {"params": list(net.parameters()) + [log_std], "mu": mu, "ls": ls, "mu_q": mu_q, "ls_q": ls_q, "u": u,
            "aux": aux, "coef": torch.randn(N, generator=g, dtype=F64)}


def test_four_matched_actors_identical_gradients_gaussian():
    s = gaussian_setup(seed=3)
    grads = {}
    for name, (kind, sc) in METHODS.items():
        terms = gaussian_actor_terms(s["mu"], s["ls"], s["mu_q"], s["ls_q"], s["u"], kind, sc, 2.0, s["aux"])
        grads[name] = flat_grad(-(s["coef"] * terms.surrogate).sum(), s["params"])
        if name == "tis_sc":
            # analytic C_1 plus residual: w(u'_j) - 1 is exactly 0 for every auxiliary sample at p = q
            c1 = gaussian_cross_entropy_center(s["mu"], s["ls"], s["mu_q"], s["ls_q"])
            assert torch.equal(terms.correction, c1)
    c1 = gaussian_cross_entropy_center(s["mu"], s["ls"], s["mu_q"], s["ls_q"])
    assert flat_grad(c1.sum(), s["params"]).abs().max() < EXACT  # grad C_1 = E_q[z] = 0 at p = q
    for name in ("sc", "tis", "tis_sc"):
        assert (grads[name] - grads["pg"]).abs().max() < EXACT
    assert grads["pg"].norm() > 1e-2


# ----------------------------------------------------------------------------
# exact IS
# ----------------------------------------------------------------------------


def test_exact_is_sc_gradient_equals_is_gradient_categorical(cat_setup):
    m, X, logq = cat_setup["model"], cat_setup["X"], cat_setup["logq"]
    S, A = logq.shape
    params = list(m.parameters())
    s_idx, a_idx = enumerated_rows(S, A)
    coef = torch.randn(S * A, generator=torch.Generator().manual_seed(9), dtype=F64)
    logp = m(X)[s_idx].log_softmax(-1)
    t_is = categorical_actor_terms(logp, logq[s_idx], a_idx, "is", False)
    t_issc = categorical_actor_terms(logp, logq[s_idx], a_idx, "is", True)
    assert float(t_is.ratio.max()) > 2.0  # genuinely off-policy, unclipped
    g_is = flat_grad(-(coef * t_is.surrogate).sum(), params)
    g_issc = flat_grad(-(coef * t_issc.surrogate).sum(), params)
    assert (g_is - g_issc).abs().max() < EXACT
    assert g_is.norm() > 1e-2
    # m_rho = sum_b q_b rho_b z_b = sum_b p_b z_b = 0 by explicit sum (the identity behind the test)
    Z = score_matrix(m, X)
    p = m(X).softmax(-1).detach()
    rho = p / logq.exp()
    m_rho = (logq.exp()[..., None] * rho[..., None] * Z).sum(1)
    assert m_rho.abs().max() < EXACT
    assert (t_issc.correction - t_is.correction).abs().min() > 1e-3  # loss scalars do differ


def test_gaussian_exact_is_center_is_exactly_zero():
    s = gaussian_setup(seed=4, mismatch=0.4)
    t_is = gaussian_actor_terms(s["mu"], s["ls"], s["mu_q"], s["ls_q"], s["u"], "is", False)
    t_issc = gaussian_actor_terms(s["mu"], s["ls"], s["mu_q"], s["ls_q"], s["u"], "is", True, aux_eps=s["aux"])
    assert torch.count_nonzero(t_issc.correction) == 0  # identity used, no Monte Carlo noise injected
    assert torch.equal(flat_grad(t_is.surrogate.sum(), s["params"]), flat_grad(t_issc.surrogate.sum(), s["params"]))
    # numerical justification of the identity: E_q[rho z] = int grad p du = 0 (1-D quadrature)
    mu_p, sp, mu_q, sq = 0.3, 0.7, -0.2, 1.1
    logq_u = lambda u: stats.norm.logpdf(u, mu_q, sq)
    rho = lambda u: math.exp(stats.norm.logpdf(u, mu_p, sp) - logq_u(u))
    z_mu = lambda u: (u - mu_p) / sp**2
    z_ls = lambda u: ((u - mu_p) / sp) ** 2 - 1.0
    for z in (z_mu, z_ls):
        val, _ = integrate.quad(lambda u: math.exp(logq_u(u)) * rho(u) * z(u), -40, 40, epsabs=1e-13, limit=200)
        assert abs(val) < EXACT


# ----------------------------------------------------------------------------
# constant reward and baseline offsets (expectations, not single batches)
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["none", "tis"])
def test_constant_reward_expected_sc_gradient_zero(cat_setup, kind):
    m, X, logq, d = cat_setup["model"], cat_setup["X"], cat_setup["logq"], cat_setup["d"]
    c = -3.7  # constant reward with zero baseline: A = c everywhere
    q = logq.exp()
    coef = c * d[:, None] * q  # expectation over s ~ d, a ~ q, fully summed
    g_sc = expected_grad(m, X, logq, coef, kind, True)
    g_nosc = expected_grad(m, X, logq, coef, kind, False)
    assert g_sc.abs().max() < EXACT
    assert g_nosc.norm() > 1e-2  # without SC the constant reward drifts along c * m_w
    # a single sample of the same SC update is not zero
    S, A = logq.shape
    one = torch.zeros(S, A, dtype=F64)
    one[2, 1] = c
    assert expected_grad(m, X, logq, one, kind, True).norm() > 1e-2


def exact_moments(model, X, logq, d, A_sa, kind, use_sc, cap=2.0):
    """Mean and trace-variance of the single-sample update A (w z - [sc] m_w) under s ~ d, a ~ q."""
    S, nA = logq.shape
    s_idx, a_idx = enumerated_rows(S, nA)
    params = list(model.parameters())
    logp = model(X)[s_idx].log_softmax(-1)
    terms = categorical_actor_terms(logp, logq[s_idx], a_idx, kind, use_sc, cap)
    per = torch.stack([flat_grad(A_sa.flatten()[i] * terms.surrogate[i], params) for i in range(S * nA)])
    prob = (d[:, None] * logq.exp()).flatten()
    mean = (prob[:, None] * per).sum(0)
    var = float((prob * ((per - mean) ** 2).sum(1)).sum())
    return mean, var


@pytest.mark.parametrize("kind", ["none", "tis"])
def test_baseline_offset_invariance_of_expected_sc_update(cat_setup, kind):
    m, X, logq, d, R = (cat_setup[k] for k in ("model", "X", "logq", "d", "R"))
    b = torch.linspace(-0.5, 0.8, R.shape[0], dtype=F64)  # some state baseline
    shape = torch.linspace(1.0, 2.0, R.shape[0], dtype=F64)  # offsets may vary by state, never by action
    base_mean, base_var = exact_moments(m, X, logq, d, R - b[:, None], kind, True)
    pg_base, _ = exact_moments(m, X, logq, d, R - b[:, None], kind, False)
    for off in (1.0, -1.0, 10.0, -10.0):
        A_sa = R - b[:, None] + (off * shape)[:, None]
        mean, var = exact_moments(m, X, logq, d, A_sa, kind, True)
        assert (mean - base_mean).abs().max() < EXACT * max(1.0, abs(off))
        if abs(off) == 10.0:
            assert abs(var - base_var) > 1e-3 * base_var  # finite-sample variance is allowed to change
        pg_mean, _ = exact_moments(m, X, logq, d, A_sa, kind, False)
        assert (pg_mean - pg_base).norm() > 1e-3  # without SC the expected update is not offset-invariant


# ----------------------------------------------------------------------------
# weighted SC centres w z, not the bare score
# ----------------------------------------------------------------------------


def test_weighted_sc_uses_expected_weighted_score(cat_setup):
    m, X, logq = cat_setup["model"], cat_setup["X"], cat_setup["logq"]
    S, A = logq.shape
    params = list(m.parameters())
    Z = score_matrix(m, X)
    q = logq.exp()
    p = m(X).softmax(-1).detach()
    w = torch.clamp(p / q, max=2.0)
    assert bool((p / q > 2.0).any()) and bool((p / q < 1.0).any())  # cap and down-weighting both active
    m_w = (q[..., None] * w[..., None] * Z).sum(1)  # E_q[w z]
    m_1 = (q[..., None] * Z).sum(1)  # E_q[z]
    s_idx, a_idx = enumerated_rows(S, A)
    logp = m(X)[s_idx].log_softmax(-1)
    terms = categorical_actor_terms(logp, logq[s_idx], a_idx, "tis", True)
    assert torch.allclose(terms.weight, w[s_idx, a_idx], rtol=0, atol=1e-14)
    wrong_gap = 0.0
    for i in range(S * A):
        s, a = int(s_idx[i]), int(a_idx[i])
        g = flat_grad(terms.surrogate[i], params)
        explicit = w[s, a] * Z[s, a] - m_w[s]
        assert (g - explicit).abs().max() < EXACT  # also proves w is detached (no log p * grad w term)
        wrong = w[s, a] * (Z[s, a] - m_1[s])  # sampled weight times bare centred score
        wrong_gap = max(wrong_gap, float((g - wrong).norm()))
    assert wrong_gap > 1e-2


# ----------------------------------------------------------------------------
# detach
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(METHODS) + ["is_sc"])
def test_detach_categorical(cat_setup, name):
    kind, sc = METHODS.get(name, ("is", True))
    m, X = cat_setup["model"], cat_setup["X"]
    q_logits = (m(X).detach() + 0.7).requires_grad_(True)
    logq = torch.log_softmax(q_logits * 1.3, -1)  # behavior log-probs carrying a graph
    A = torch.randn(X.shape[0], dtype=F64, requires_grad=True)
    logp = m(X).log_softmax(-1)
    terms = categorical_actor_terms(logp, logq, torch.arange(X.shape[0]) % 4, kind, sc)
    assert not terms.weight.requires_grad and not terms.ratio.requires_grad and not terms.support_gap.requires_grad
    loss = -(A.detach() * terms.surrogate).sum()  # trainers pass sg(A)
    loss.backward()
    assert q_logits.grad is None and A.grad is None
    grads = [p.grad for p in m.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0


@pytest.mark.parametrize("kind,sc,mode", [("none", False, "cv"), ("none", True, "cv"), ("tis", False, "cv"),
                                          ("tis", True, "cv"), ("tis", True, "direct"), ("is", True, "cv")])
def test_detach_gaussian(kind, sc, mode):
    s = gaussian_setup(seed=6, mismatch=0.3)
    mu_q = s["mu_q"].clone().requires_grad_(True)
    ls_q = s["ls_q"].clone().requires_grad_(True)
    eps = torch.randn_like(s["mu_q"])
    u = mu_q + ls_q.exp() * eps  # a reparameterised behavior sample: its graph must be cut
    aux = s["aux"].clone().requires_grad_(True)
    A = s["coef"].clone().requires_grad_(True)
    terms = gaussian_actor_terms(s["mu"], s["ls"], mu_q, ls_q, u, kind, sc, 2.0, aux, center_mode=mode)
    assert not terms.weight.requires_grad and not terms.ratio.requires_grad
    (-(A.detach() * terms.surrogate).sum()).backward()
    for leaf in (mu_q, ls_q, aux, A):
        assert leaf.grad is None
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in s["params"])


# ----------------------------------------------------------------------------
# Gaussian centre
# ----------------------------------------------------------------------------


def test_gaussian_center_gradient_matches_finite_differences():
    g = torch.Generator().manual_seed(21)
    d = 3
    mu_p = torch.randn(d, generator=g, dtype=F64).requires_grad_(True)
    ls_p = (0.3 * torch.randn(d, generator=g, dtype=F64)).requires_grad_(True)
    mu_q = torch.randn(d, generator=g, dtype=F64)
    ls_q = 0.3 * torch.randn(d, generator=g, dtype=F64)
    c1 = gaussian_cross_entropy_center(mu_p[None], ls_p[None], mu_q[None], ls_q[None]).sum()
    g_mu, g_ls = torch.autograd.grad(c1, (mu_p, ls_p))
    h = 1e-6
    f = lambda mp, lp: float(gaussian_cross_entropy_center(mp[None], lp[None], mu_q[None], ls_q[None]).sum())
    with torch.no_grad():
        for j in range(d):
            e = torch.zeros(d, dtype=F64)
            e[j] = h
            fd_mu = (f(mu_p + e, ls_p) - f(mu_p - e, ls_p)) / (2 * h)
            fd_ls = (f(mu_p, ls_p + e) - f(mu_p, ls_p - e)) / (2 * h)
            assert abs(fd_mu - float(g_mu[j])) < 1e-7
            assert abs(fd_ls - float(g_ls[j])) < 1e-7


def test_gaussian_center_gradient_equals_monte_carlo_mean_score():
    g = torch.Generator().manual_seed(22)
    d, n = 2, 200_000
    mu0, ls0 = torch.tensor([0.4, -0.3], dtype=F64), torch.tensor([-0.2, 0.25], dtype=F64)
    mu_q, ls_q = torch.tensor([-0.1, 0.5], dtype=F64), torch.tensor([0.1, -0.15], dtype=F64)
    # per-row copies of the learner parameters -> autograd gives one score per sample
    mu_p = mu0.expand(n, d).clone().requires_grad_(True)
    ls_p = ls0.expand(n, d).clone().requires_grad_(True)
    u = mu_q + ls_q.exp() * torch.randn(n, d, generator=g, dtype=F64)
    z_mu, z_ls = torch.autograd.grad(gaussian_logprob(u, mu_p, ls_p).sum(), (mu_p, ls_p))
    mp, lp = mu0.clone().requires_grad_(True), ls0.clone().requires_grad_(True)
    m_mu, m_ls = torch.autograd.grad(gaussian_cross_entropy_center(mp[None], lp[None], mu_q[None], ls_q[None]).sum(),
                                     (mp, lp))
    for z, m in ((z_mu, m_mu), (z_ls, m_ls)):
        se = z.std(0) / math.sqrt(n)
        assert torch.all((z.mean(0) - m).abs() < N_SE * se)
        assert torch.all(m.abs() > 10 * se)  # the centre is far from zero here, so the check is not vacuous
    # constant reward: the SC update c (z - m_1) has mean zero; the single-sample update does not
    c = 2.5
    upd = c * (z_mu - m_mu)
    assert torch.all(upd.mean(0).abs() < N_SE * upd.std(0) / math.sqrt(n))
    assert float(upd[0].norm()) > 1e-3


def per_row_center(mu0, ls0, mu_q, ls_q, R, K, mode, seed, cap=2.0):
    """R independent auxiliary-sample estimates of the TIS weighted centre m_w (gradient wrt mu, log std)."""
    d = mu0.shape[0]
    g = torch.Generator().manual_seed(seed)
    mu_p = mu0.expand(R, d).clone().requires_grad_(True)
    ls_p = ls0.expand(R, d).clone().requires_grad_(True)
    mq, lq = mu_q.expand(R, d), ls_q.expand(R, d)
    u = mq.clone()  # the reward-producing action is irrelevant to the centre
    aux = torch.randn(R, K, d, generator=g, dtype=F64)
    terms = gaussian_actor_terms(mu_p, ls_p, mq, lq, u, "tis", True, cap, aux, center_mode=mode)
    gm, gl = torch.autograd.grad(terms.correction.sum(), (mu_p, ls_p))
    return torch.cat([gm, gl], 1)


def test_tis_center_control_variate_and_direct_agree_and_shrink_with_k():
    mu0, ls0 = torch.tensor([0.5, -0.2], dtype=F64), torch.tensor([-0.1, 0.2], dtype=F64)
    mu_q, ls_q = torch.tensor([-0.2, 0.3], dtype=F64), torch.tensor([0.15, -0.1], dtype=F64)
    R = 4000
    est = {(mode, K): per_row_center(mu0, ls0, mu_q, ls_q, R, K, mode, seed=100 + K + (mode == "direct"))
           for mode in ("cv", "direct") for K in (4, 16, 64)}
    ref = est[("direct", 64)]
    for key, e in est.items():
        se = torch.sqrt(e.var(0) / R + ref.var(0) / R)
        assert torch.all((e.mean(0) - ref.mean(0)).abs() < N_SE * se), key
    for mode in ("cv", "direct"):
        v4, v64 = est[(mode, 4)].var(0).sum(), est[(mode, 64)].var(0).sum()
        assert v64 < v4 / 8  # ~ 1/K scaling (ideal ratio 16)
    # SC with w = 1 would centre with m_1; the weighted centre differs here
    mp, lp = mu0.clone().requires_grad_(True), ls0.clone().requires_grad_(True)
    m1 = torch.cat(torch.autograd.grad(gaussian_cross_entropy_center(mp[None], lp[None], mu_q[None], ls_q[None]).sum(),
                                       (mp, lp)))
    assert (ref.mean(0) - m1).abs().max() > N_SE * (ref.std(0) / math.sqrt(R)).max()


def test_gaussian_kl_matches_quadrature():
    mu_q, sq, mu_p, sp = 0.2, 0.8, -0.4, 1.3
    val, _ = integrate.quad(lambda u: stats.norm.pdf(u, mu_q, sq) * (stats.norm.logpdf(u, mu_q, sq)
                                                                       - stats.norm.logpdf(u, mu_p, sp)),
                            -np.inf, np.inf, epsabs=1e-13)
    t = lambda x: torch.tensor([[x]], dtype=F64)
    kl = gaussian_kl(t(mu_q), t(math.log(sq)), t(mu_p), t(math.log(sp)))
    assert abs(float(kl) - val) < 1e-10


# ----------------------------------------------------------------------------
# tanh-squashed bounded actions
# ----------------------------------------------------------------------------


LOWS_HIGHS = [(np.array([-2.0]), np.array([2.0])),  # Pendulum, scale 2
              (np.array([-1.0, -0.5]), np.array([3.0, 0.5]))]  # asymmetric, scale (2, 0.5), bias (1, 0)


def tanh_actor(low, high, seed=0):
    torch.manual_seed(seed)
    return TanhGaussianActor(3, len(low), [8], -0.4, (-5.0, 2.0), low, high).double()


@pytest.mark.parametrize("low,high", LOWS_HIGHS)
def test_tanh_action_logprob_is_change_of_variables_density(low, high):
    actor = tanh_actor(low, high)
    scale, bias = (high - low) / 2, (high + low) / 2
    assert np.allclose(actor.action_scale.numpy(), scale) and np.allclose(actor.action_bias.numpy(), bias)
    d = len(low)
    mu = torch.tensor([0.3, -0.6][:d], dtype=F64)
    ls = torch.tensor([-0.2, 0.4][:d], dtype=F64)
    sig = ls.exp().numpy()
    rng = np.random.default_rng(0)
    a = low + (high - low) * rng.uniform(0.02, 0.98, size=(50, d))
    u = np.arctanh((a - bias) / scale)
    logp_a = actor.action_logprob(torch.as_tensor(u), mu, ls).numpy()
    # numeric density of a: derivative of the CDF P(A_j <= a_j) = Phi((atanh((a_j - b_j)/s_j) - mu_j) / sigma_j)
    cdf = lambda x, j: stats.norm.cdf((np.arctanh((x - bias[j]) / scale[j]) - mu.numpy()[j]) / sig[j])
    h = 1e-6
    dens = np.ones(len(a))
    for j in range(d):
        dens *= (cdf(a[:, j] + h, j) - cdf(a[:, j] - h, j)) / (2 * h)
    assert np.allclose(np.exp(logp_a), dens, rtol=1e-6, atol=0)
    # the transformed density integrates to one over each (low_j, high_j) (one-dim actor per factor)
    for j in range(d):
        a1 = tanh_actor(low[j:j + 1], high[j:j + 1])

        def f(x, a1=a1, j=j):
            uu = torch.tensor([[math.atanh((x - bias[j]) / scale[j])]], dtype=F64)
            return math.exp(float(a1.action_logprob(uu, mu[j:j + 1], ls[j:j + 1])))

        total, _ = integrate.quad(f, low[j], high[j], epsabs=1e-11, limit=200)
        assert abs(total - 1.0) < 1e-8


def test_tanh_jacobian_stable_and_cancels_in_ratio():
    scale = torch.tensor([2.0, 0.5], dtype=F64)
    u = torch.linspace(-5, 5, 41, dtype=F64)[:, None].expand(41, 2)
    naive = (torch.log(scale) + torch.log1p(-torch.tanh(u) ** 2)).sum(-1)
    assert (tanh_log_det_jacobian(u, scale) - naive).abs().max() < 1e-10
    big = torch.tensor([[30.0, -40.0]], dtype=F64)
    assert torch.isfinite(tanh_log_det_jacobian(big, scale)).all()  # naive log(1 - tanh^2) would be -inf
    actor = tanh_actor(*LOWS_HIGHS[1])
    g = torch.Generator().manual_seed(1)
    uu = torch.randn(20, 2, generator=g, dtype=F64)
    mp, lp = torch.randn(20, 2, generator=g, dtype=F64), 0.2 * torch.randn(20, 2, generator=g, dtype=F64)
    mq, lq = torch.randn(20, 2, generator=g, dtype=F64), 0.2 * torch.randn(20, 2, generator=g, dtype=F64)
    lr_action = actor.action_logprob(uu, mp, lp) - actor.action_logprob(uu, mq, lq)
    lr_latent = gaussian_logprob(uu, mp, lp) - gaussian_logprob(uu, mq, lq)
    assert (lr_action - lr_latent).abs().max() < 1e-12


@pytest.mark.parametrize("low,high", LOWS_HIGHS)
def test_behavior_sample_latent_action_and_logprob_consistent(low, high):
    actor = tanh_actor(low, high, seed=3).float()
    snap = Snapshot(0, {k: v.clone() for k, v in actor.state_dict().items()}, "h")
    beh = BehaviorPolicy(actor, snap)
    obs = np.random.default_rng(0).standard_normal((500, 3)).astype(np.float32)
    a, info = beh.sample(obs, np.random.default_rng(1))
    with torch.no_grad():
        mu, ls = actor(torch.as_tensor(obs))
    assert np.array_equal(info["mu_q"], mu.double().numpy()) and np.array_equal(info["log_std_q"], ls.double().numpy())
    scale, bias = (high - low) / 2, (high + low) / 2
    assert np.allclose(a, scale * np.tanh(info["latent"]) + bias, rtol=0, atol=1e-12)
    assert np.all(a > low) and np.all(a < high)
    lat = torch.as_tensor(info["latent"])
    ref = gaussian_logprob(lat, torch.as_tensor(info["mu_q"]), torch.as_tensor(info["log_std_q"]))
    assert np.allclose(info["behavior_logp"], ref.numpy(), rtol=0, atol=1e-10)  # recorded = latent density
    # the env-action density follows from it through the shared Jacobian
    act_lp = actor.double().action_logprob(lat, torch.as_tensor(info["mu_q"]), torch.as_tensor(info["log_std_q"]))
    jac = tanh_log_det_jacobian(lat, torch.as_tensor(scale))
    assert np.allclose(act_lp.numpy(), info["behavior_logp"] - jac.numpy(), rtol=0, atol=1e-10)


# ----------------------------------------------------------------------------
# masks and support
# ----------------------------------------------------------------------------


def test_masked_log_softmax_normalises_over_valid_actions():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(4, 5, generator=g, dtype=F64)
    valid = torch.tensor([[1, 1, 0, 1, 0], [1, 1, 1, 1, 1], [0, 0, 0, 1, 0], [0, 1, 1, 0, 1]], dtype=torch.bool)
    lp = masked_log_softmax(logits, valid)
    assert torch.all(lp[~valid] == -math.inf)
    assert (torch.logsumexp(lp, -1)).abs().max() < 1e-14
    ref = torch.cat([torch.log_softmax(logits[i, valid[i]], -1) for i in range(4)])
    assert (lp[valid] - ref).abs().max() < 1e-14
    with pytest.raises(SupportError):
        masked_log_softmax(logits, torch.zeros_like(valid))


@pytest.mark.parametrize("name", list(METHODS) + ["is", "is_sc"])
def test_masked_actions_produce_no_nan(name):
    kind, sc = METHODS.get(name, ("is", name == "is_sc"))
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(6, 5, generator=g, dtype=F64, requires_grad=True)
    valid = torch.tensor([[1, 1, 0, 1, 0]] * 3 + [[1, 1, 1, 1, 1]] * 3, dtype=torch.bool)
    logp = masked_log_softmax(logits, valid)
    # behavior shares the learner mask (q = 0 exactly where invalid)
    logq = masked_log_softmax(logits.detach() + torch.randn(6, 5, generator=g, dtype=F64), valid)
    actions = torch.tensor([0, 1, 3, 2, 4, 0])
    terms = categorical_actor_terms(logp, logq, actions, kind, sc)
    loss = -(torch.randn(6, generator=g, dtype=F64) * terms.surrogate).sum() - 0.01 * categorical_entropy(logp).sum()
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.all(logits.grad[~valid] == 0)
    assert torch.all(terms.support_gap == 0)
    assert torch.isfinite(categorical_kl(logq, logp.detach())).all()


def test_support_violations_raise():
    g = torch.Generator().manual_seed(2)
    logits = torch.randn(3, 4, generator=g, dtype=F64)
    valid = torch.tensor([[1, 1, 1, 0]] * 3, dtype=torch.bool)
    logp = masked_log_softmax(logits, valid)
    logq_full = torch.log_softmax(torch.randn(3, 4, generator=g, dtype=F64), -1)  # q > 0 on learner-masked action 3
    with pytest.raises(SupportError):  # SC centre would need log p on an action the learner masks out
        categorical_actor_terms(logp, logq_full, torch.tensor([0, 1, 2]), "none", True)
    for kind in ("none", "tis", "is"):
        with pytest.raises(SupportError):  # behavior sampled a learner-masked action
            categorical_actor_terms(logp, logq_full, torch.tensor([0, 3, 2]), kind, False)
    logq_zero = masked_log_softmax(torch.randn(3, 4, generator=g, dtype=F64), torch.tensor([[1, 1, 0, 1]] * 3,
                                                                                            dtype=torch.bool))
    with pytest.raises(SupportError):  # recorded behavior probability of the sampled action is zero
        categorical_actor_terms(torch.log_softmax(logits, -1), logq_zero, torch.tensor([0, 2, 1]), "tis", True)
    # weighted centres: rho = 0 on a learner-masked action; must never come out as NaN
    for kind in ("tis", "is"):
        try:
            t = categorical_actor_terms(logp, logq_full, torch.tensor([0, 1, 2]), kind, True)
        except SupportError:
            continue
        assert torch.isfinite(t.correction).all()


@pytest.mark.parametrize("kind", ["none", "tis"])
def test_zero_behavior_mass_contributes_nothing_and_support_gap_is_exact(kind):
    torch.manual_seed(4)
    model = tiny_policy(3, 4, seed=4)
    X = torch.randn(5, 3, dtype=F64)
    logp = model(X).log_softmax(-1)
    q_valid = torch.tensor([[1, 1, 0, 1]] * 5, dtype=torch.bool)
    logq = masked_log_softmax(torch.randn(5, 4, dtype=F64), q_valid)  # q = 0 on action 2, learner p > 0 there
    actions = torch.tensor([0, 1, 3, 0, 1])
    terms = categorical_actor_terms(logp, logq, actions, kind, True)
    p = logp.detach().exp()
    assert torch.equal(terms.support_gap, p[:, 2])  # learner mass on q = 0 actions, no epsilon
    q = logq.exp()
    w = torch.ones_like(q) if kind == "none" else torch.clamp(p / q, max=2.0)
    keep = [0, 1, 3]
    explicit = (q[:, keep] * w[:, keep] * logp[:, keep]).sum(-1)
    assert (terms.correction - explicit).abs().max() < 1e-14
    params = list(model.parameters())
    Z = score_matrix(model, X)
    g = flat_grad(terms.correction.sum(), params)
    assert (g - (q[:, keep, None] * w[:, keep, None] * Z[:, keep]).sum((0, 1))).abs().max() < EXACT


# ----------------------------------------------------------------------------
# small diagnostics used in every metrics record
# ----------------------------------------------------------------------------


def test_weights_kl_and_ess_helpers():
    lr = torch.tensor([-1.0, 0.0, 0.5, 2.0], dtype=F64)
    assert torch.equal(importance_weight(lr, "none", 2.0), torch.ones(4, dtype=F64))
    assert torch.allclose(importance_weight(lr, "tis", 2.0), torch.clamp(lr.exp(), max=2.0), atol=0, rtol=0)
    assert torch.allclose(importance_weight(lr, "is", 2.0), lr.exp(), atol=0, rtol=0)
    assert ess(torch.full((37,), 0.3)) == pytest.approx(37.0, abs=1e-12)
    w = torch.tensor([1.0, 2.0, 3.0])
    assert ess(w) == pytest.approx(36.0 / 14.0, abs=1e-12)
    logq = torch.log(torch.tensor([[0.5, 0.5, 0.0]], dtype=F64))
    logp = torch.log(torch.tensor([[0.25, 0.25, 0.5]], dtype=F64))
    assert float(categorical_kl(logq, logp)) == pytest.approx(math.log(2.0), abs=1e-14)
    assert math.isinf(float(categorical_kl(logp, logq)))  # p > 0 where q = 0: explicit +inf, no epsilon
