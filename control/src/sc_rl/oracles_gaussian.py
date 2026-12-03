"""Gaussian quadratic bandit and Gaussian score-centre oracles (PROPOSAL.md 2.5, 5.1, 6.2, 10.1, 11).

Latent (pre-tanh) diagonal Gaussians: learner p = N(mu_p, diag sigma_p^2) with parameters
theta = (mu_p, log sigma_p) and behavior q = N(mu_q, diag sigma_q^2).  The score is

    z(u) = [(u - mu_p) / sigma_p^2,  ((u - mu_p) / sigma_p)^2 - 1].

* bare centre m_1 = E_q[z]: analytic (autograd of estimators.gaussian_cross_entropy_center), central finite
  differences and Gauss-Hermite quadrature (exact: the score is a degree-2 polynomial);
* TIS centre m_w = E_q[min(rho, c) z]: closed form in 1-D (truncated-Gaussian moments on the intervals where
  log rho >= log c, a quadratic), iterated in 2-D (inner closed form, outer adaptive quadrature with the kinks as
  breakpoints).  Tensor Gauss-Hermite is reported only as a convergence study (the cap makes the integrand
  non-smooth).  8-D: controlled Monte Carlo only;
* Monte Carlo centres come from the production estimators.gaussian_actor_terms ('cv' = analytic m_1 + mean_j
  (w_j - 1) z_j, 'direct' = mean_j w_j z_j) with auxiliary draws from the independent 'aux' RNG stream.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import quad_vec

from .estimators import gaussian_actor_terms, gaussian_cross_entropy_center, gaussian_kl
from .utils import make_streams, to_jsonable, write_json

DT = torch.float64
SQRT2 = math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
MODES = ("cv", "direct")
# (mean shift in units of sigma_p per dim, log-std shift).  A wider behavior bounds rho (no clipping in 1-D at
# cap 2); a narrower one makes rho unbounded in the tails, so the cap always binds.
DEFAULT_MISMATCH = {"mean": (0.5, 0.0), "var_wide": (0.0, 0.3), "var_narrow": (0.0, -0.3), "both": (0.5, -0.3)}


# ----------------------------------------------------------------------------
# Problem
# ----------------------------------------------------------------------------


@dataclass
class DiagGaussian:
    mu: np.ndarray
    log_std: np.ndarray

    def __post_init__(self):
        self.mu = np.atleast_1d(np.asarray(self.mu, dtype=np.float64))
        self.log_std = np.broadcast_to(np.asarray(self.log_std, dtype=np.float64), self.mu.shape).copy()

    @property
    def std(self) -> np.ndarray:
        return np.exp(self.log_std)

    @property
    def dim(self) -> int:
        return self.mu.shape[0]

    def logpdf(self, u: np.ndarray) -> np.ndarray:
        t = (u - self.mu) / self.std
        return -0.5 * (t**2 + 2 * self.log_std + math.log(2 * math.pi)).sum(-1)


@dataclass
class QuadraticBandit:
    """r(u) = -(u - c)^T M (u - c) + offset, M symmetric PSD."""

    center: np.ndarray
    M: np.ndarray
    offset: float = 0.0

    def __post_init__(self):
        self.center = np.atleast_1d(np.asarray(self.center, dtype=np.float64))
        self.M = np.asarray(self.M, dtype=np.float64).reshape(self.center.shape[0], self.center.shape[0])
        if not np.allclose(self.M, self.M.T) or np.linalg.eigvalsh(self.M).min() < -1e-12:
            raise ValueError("M must be symmetric positive semi-definite")

    def reward(self, u: np.ndarray) -> np.ndarray:
        x = u - self.center
        return -np.einsum("...i,ij,...j->...", x, self.M, x) + self.offset

    def value(self, g: DiagGaussian) -> float:
        """E_g[r] = -[(mu - c)^T M (mu - c) + sum_j M_jj sigma_j^2] + offset."""
        x = g.mu - self.center
        return float(-(x @ self.M @ x + np.diag(self.M) @ g.std**2) + self.offset)


def expected_return_torch(bandit: QuadraticBandit, mu: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    x = mu - torch.as_tensor(bandit.center)
    M = torch.as_tensor(bandit.M)
    return -(x @ M @ x + torch.diagonal(M) @ torch.exp(2 * log_std)) + bandit.offset


def analytic_gradient(bandit: QuadraticBandit, p: DiagGaussian) -> np.ndarray:
    """grad_(mu, log sigma) J = [-2 M (mu - c), -2 diag(M) sigma^2]."""
    return np.concatenate([-2 * bandit.M @ (p.mu - bandit.center), -2 * np.diag(bandit.M) * p.std**2])


def autograd_gradient(bandit: QuadraticBandit, p: DiagGaussian) -> np.ndarray:
    mu = torch.as_tensor(p.mu).clone().requires_grad_(True)
    ls = torch.as_tensor(p.log_std).clone().requires_grad_(True)
    gm, gl = torch.autograd.grad(expected_return_torch(bandit, mu, ls), [mu, ls])
    return torch.cat([gm, gl]).numpy()


def random_quadratic_bandit(dim: int, seed: int = 0, offset: float = 0.0) -> QuadraticBandit:
    g = np.random.default_rng([seed, 41, dim])
    B = g.standard_normal((dim, dim)) / math.sqrt(dim)
    return QuadraticBandit(g.standard_normal(dim), B @ B.T + 0.5 * np.eye(dim), offset)


def random_learner(dim: int, seed: int = 0) -> DiagGaussian:
    g = np.random.default_rng([seed, 42, dim])
    return DiagGaussian(0.5 * g.standard_normal(dim), math.log(0.6) + 0.1 * g.standard_normal(dim))


def mismatched_behavior(p: DiagGaussian, mean_shift: float, log_std_shift: float) -> DiagGaussian:
    """q with mu_q = mu_p + mean_shift * sigma_p (every dim) and log sigma_q = log sigma_p + log_std_shift."""
    return DiagGaussian(p.mu + mean_shift * p.std, p.log_std + log_std_shift)


def kl_qp(q: DiagGaussian, p: DiagGaussian) -> float:
    t = lambda x: torch.as_tensor(x)  # noqa: E731
    return float(gaussian_kl(t(q.mu), t(q.log_std), t(p.mu), t(p.log_std)))


def score(p: DiagGaussian, u: np.ndarray) -> np.ndarray:
    """z(u) [..., 2D] = [(u - mu)/sigma^2, ((u - mu)/sigma)^2 - 1]."""
    t = (u - p.mu) / p.std
    return np.concatenate([t / p.std, t**2 - 1.0], axis=-1)


# ----------------------------------------------------------------------------
# Bare centre m_1 = E_q[z]
# ----------------------------------------------------------------------------


def center_analytic(p: DiagGaussian, q: DiagGaussian) -> np.ndarray:
    vp = p.std**2
    return np.concatenate([(q.mu - p.mu) / vp, -1.0 + (q.std**2 + (q.mu - p.mu) ** 2) / vp])


def center_autograd(p: DiagGaussian, q: DiagGaussian) -> np.ndarray:
    """grad_theta of the production C_1 = E_q log p (behavior detached)."""
    mu = torch.as_tensor(p.mu).clone().requires_grad_(True)
    ls = torch.as_tensor(p.log_std).clone().requires_grad_(True)
    c1 = gaussian_cross_entropy_center(mu, ls, torch.as_tensor(q.mu), torch.as_tensor(q.log_std))
    gm, gl = torch.autograd.grad(c1, [mu, ls])
    return torch.cat([gm, gl]).numpy()


def center_finite_difference(p: DiagGaussian, q: DiagGaussian, h: float = 1e-6) -> np.ndarray:
    def c1(mu, ls):
        with torch.no_grad():
            return float(gaussian_cross_entropy_center(torch.as_tensor(mu), torch.as_tensor(ls),
                                                       torch.as_tensor(q.mu), torch.as_tensor(q.log_std)))

    D = p.dim
    out = np.zeros(2 * D)
    for i in range(D):
        e = np.zeros(D)
        e[i] = h
        out[i] = (c1(p.mu + e, p.log_std) - c1(p.mu - e, p.log_std)) / (2 * h)
        out[D + i] = (c1(p.mu, p.log_std + e) - c1(p.mu, p.log_std - e)) / (2 * h)
    return out


def gh_rule(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Probabilists' Gauss-Hermite nodes/weights for E_{N(0,1)}[f]: exact for polynomials of degree <= 2n - 1."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x, w / math.sqrt(2.0 * math.pi)


def gh_tensor(g: DiagGaussian, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Tensor-product nodes u [n^D, D] and weights for E_g[f(u)]."""
    x, w = gh_rule(n)
    grids = np.meshgrid(*([x] * g.dim), indexing="ij")
    wgrid = np.meshgrid(*([w] * g.dim), indexing="ij")
    X = np.stack([a.ravel() for a in grids], -1)
    W = np.prod(np.stack([a.ravel() for a in wgrid], -1), -1)
    return g.mu + g.std * X, W


def center_quadrature(p: DiagGaussian, q: DiagGaussian, n: int = 4) -> np.ndarray:
    """E_q[z] dimension by dimension with 1-D Gauss-Hermite (the score is separable; exact for n >= 2)."""
    x, w = gh_rule(n)
    out = np.zeros(2 * p.dim)
    for j in range(p.dim):
        u = q.mu[j] + q.std[j] * x
        t = (u - p.mu[j]) / p.std[j]
        out[j] = w @ (t / p.std[j])
        out[p.dim + j] = w @ (t**2 - 1.0)
    return out


# ----------------------------------------------------------------------------
# Expected updates of the quadratic bandit (exact by Gauss-Hermite: polynomial integrands)
# ----------------------------------------------------------------------------


IS_NODES = 96  # 1-D Gauss-Hermite nodes per dim for E_q[rho f] (rho is not polynomial; converged to ~1e-14)


def expected_update(bandit: QuadraticBandit, p: DiagGaussian, q: DiagGaussian, kind: str, b: float = 0.0,
                    *, is_nodes: int = IS_NODES) -> np.ndarray:
    """Expected update under the behavior q, each kind from its own literal integrand (b actually used).

    pg: E_q[(r - b) z]                 3-node tensor Gauss-Hermite under q (exact: per-dim degree <= 4).
    sc: E_q[(r - b) grad(log p(u) - C_1)] on the same rule, the gradient taken through the production
        estimators.gaussian_actor_terms SC surrogate (C_1 = analytic E_q log p), not via the drift identity.
    is: E_q[rho (r - b) z], rho = p/q  Gauss-Hermite in the q coordinates with rho evaluated explicitly
        (see is_update_q_quadrature); converged, not exact.
    """
    if kind == "pg":
        u, w = gh_tensor(q, 3)
        return np.einsum("n,n,nk->k", w, bandit.reward(u) - b, score(p, u))
    if kind == "sc":
        return _sc_update_production(bandit, p, q, b)
    if kind == "is":
        return is_update_q_quadrature(bandit, p, q, b, is_nodes)
    raise ValueError(kind)


def _sc_update_production(bandit: QuadraticBandit, p: DiagGaussian, q: DiagGaussian, b: float) -> np.ndarray:
    u, w = gh_tensor(q, 3)
    N = len(w)
    mu = torch.as_tensor(p.mu).clone().requires_grad_(True)
    ls = torch.as_tensor(p.log_std).clone().requires_grad_(True)
    terms = gaussian_actor_terms(mu.expand(N, -1), ls.expand(N, -1), _rows(q.mu, N), _rows(q.log_std, N),
                                 torch.as_tensor(u), "none", True)
    coef = torch.as_tensor(w * (bandit.reward(u) - b))
    gm, gl = torch.autograd.grad((coef * terms.surrogate).sum(), [mu, ls])
    return torch.cat([gm, gl]).numpy()


def q_coordinate_rule(p: DiagGaussian, q: DiagGaussian, n: int = IS_NODES) -> tuple[np.ndarray, np.ndarray]:
    """Per-dim nodes U [D, n] of q_j and weights W [D, n] = GH weight x rho_j(U), rho_j = p_j / q_j explicit.

    sum_n W[j] f(U[j]) -> E_{q_j}[rho_j f].  rho_j f is entire and grows like exp(a x^2) with a < 1/2 in the
    standardized q coordinate x, so the rule converges (slowly when sigma_q << sigma_p).
    """
    x, w = gh_rule(n)
    U = q.mu[:, None] + q.std[:, None] * x[None, :]
    tp = (U - p.mu[:, None]) / p.std[:, None]
    log_rho = -0.5 * tp**2 - p.log_std[:, None] + 0.5 * x[None, :] ** 2 + q.log_std[:, None]
    return U, w[None, :] * np.exp(log_rho)


def is_update_q_quadrature(bandit: QuadraticBandit, p: DiagGaussian, q: DiagGaussian, b: float = 0.0,
                           n: int = IS_NODES) -> np.ndarray:
    """E_q[rho (r - b) z] by the tensor product of the 1-D q-coordinate rules.

    q, rho and the score factorize over dims, and (r - b) z_k = -sum_il M_il x_i x_l z_k + (offset - b) z_k is a
    sum of products of <= 3 one-dimensional factors, so the tensor rule reduces exactly to products of 1-D sums
    S[j, a, k] = sum_n W_j x_j^a f_k with x = u - c, f_0 = 1, f_1 = z_mu, f_2 = z_logstd.
    """
    U, W = q_coordinate_rule(p, q, n)
    D = p.dim
    X = U - bandit.center[:, None]
    tp = (U - p.mu[:, None]) / p.std[:, None]
    F = np.stack([np.ones_like(U), tp / p.std[:, None], tp**2 - 1.0])         # [3, D, n]
    Xa = np.stack([np.ones_like(X), X, X**2])                                  # [3, D, n]
    S = np.einsum("jn,ajn,kjn->jak", W, Xa, F)                                 # [D, 3, 3]

    def E(*factors) -> float:  # factors: (dim, power of x, score type); same-dim factors multiply
        a, k = np.zeros(D, dtype=int), np.zeros(D, dtype=int)
        for j, aj, kj in factors:
            a[j] += aj
            k[j] = max(k[j], kj)
        return float(np.prod(S[np.arange(D), a, k]))

    out = np.zeros(2 * D)
    for typ in (1, 2):
        for k in range(D):
            acc = (bandit.offset - b) * E((k, 0, typ))
            for i in range(D):
                for j in range(D):
                    acc -= bandit.M[i, j] * E((i, 1, 0), (j, 1, 0), (k, 0, typ))
            out[(typ - 1) * D + k] = acc
    return out


def conditional_identity_gaussian(bandit: QuadraticBandit, p: DiagGaussian, q: DiagGaussian, b: float) -> dict:
    """E_q[(r - b) z] = Cov_q(r, z) + (V^q - b) m_1 and E_q[(r - b)(z - m_1)] = Cov_q(r, z).

    The left sides come from expected_update (literal pg integrand; production SC surrogate with b used), the
    covariance from E_q[(r - V^q)(z - m_1)] with analytic V^q and m_1.
    """
    u, w = gh_tensor(q, 3)
    z = score(p, u)
    vq = bandit.value(q)
    m1 = center_analytic(p, q)
    cov = np.einsum("n,n,nk->k", w, bandit.reward(u) - vq, z - m1)
    lhs = expected_update(bandit, p, q, "pg", b)
    sc = expected_update(bandit, p, q, "sc", b)
    return {"decomposition_error": float(np.abs(lhs - cov - (vq - b) * m1).max()),
            "centered_minus_cov_error": float(np.abs(sc - cov).max()), "vq_quadrature_error": abs(w @ bandit.reward(u) - vq)}


# ----------------------------------------------------------------------------
# TIS centre m_w = E_q[min(rho, c) z]: high-precision truth in 1-D / 2-D
# ----------------------------------------------------------------------------


def _logratio_coeffs(p: DiagGaussian, q: DiagGaussian, j: int) -> tuple[float, float, float]:
    """log rho_j(x) = a x^2 + b x + c for dimension j."""
    mp, sp, mq, sq = p.mu[j], p.std[j], q.mu[j], q.std[j]
    a = 0.5 * (1.0 / sq**2 - 1.0 / sp**2)
    b = mp / sp**2 - mq / sq**2
    c = -0.5 * mp**2 / sp**2 + 0.5 * mq**2 / sq**2 - p.log_std[j] + q.log_std[j]
    return float(a), float(b), float(c)


def _quad_ge(a: float, b: float, c: float) -> list[tuple[float, float]]:
    """Intervals where a x^2 + b x + c >= 0 (touching points have measure zero)."""
    if a == 0.0:
        if b == 0.0:
            return [(-math.inf, math.inf)] if c >= 0 else []
        x0 = -c / b
        return [(x0, math.inf)] if b > 0 else [(-math.inf, x0)]
    disc = b * b - 4.0 * a * c
    if disc <= 0.0:
        return [(-math.inf, math.inf)] if a > 0 else []
    qq = -0.5 * (b + math.copysign(math.sqrt(disc), b))
    r1, r2 = sorted((qq / a, c / qq))
    return [(-math.inf, r1), (r2, math.inf)] if a > 0 else [(r1, r2)]


def _complement(iv: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out, lo = [], -math.inf
    for a, b in sorted(iv):
        if a > lo:
            out.append((lo, a))
        lo = max(lo, b)
    if lo < math.inf:
        out.append((lo, math.inf))
    return out


def _phi(t: float) -> float:
    return 0.0 if math.isinf(t) else INV_SQRT2PI * math.exp(-0.5 * t * t)


def _tphi(t: float) -> float:
    return 0.0 if math.isinf(t) else t * INV_SQRT2PI * math.exp(-0.5 * t * t)


def _interval_moments(lo: float, hi: float, m: float, s: float, mp: float, sp: float) -> tuple[float, float, float]:
    """(E[1_I], E[1_I z_mu], E[1_I z_ls]) under N(m, s^2), score taken w.r.t. N(mp, sp^2)."""
    al, be = (lo - m) / s, (hi - m) / s
    if al > 0:
        T0 = 0.5 * (math.erfc(al / SQRT2) - math.erfc(be / SQRT2))
    else:
        T0 = 0.5 * (math.erfc(-be / SQRT2) - math.erfc(-al / SQRT2))
    T1 = _phi(al) - _phi(be)
    T2 = T0 + _tphi(al) - _tphi(be)
    dl = m - mp
    e1 = s * T1 + dl * T0
    e2 = s * s * T2 + 2.0 * s * dl * T1 + dl * dl * T0
    return T0, e1 / sp**2, e2 / sp**2 - T0


def _dim_parts(p: DiagGaussian, q: DiagGaussian, j: int, L: float) -> tuple[np.ndarray, np.ndarray]:
    """For dimension j and threshold L: p-moments on {log rho_j < L} and q-moments on {log rho_j >= L}."""
    a, b, c = _logratio_coeffs(p, q, j)
    R = _quad_ge(a, b, c - L)
    P = np.zeros(3)
    Q = np.zeros(3)
    for lo, hi in _complement(R):
        P += _interval_moments(lo, hi, p.mu[j], p.std[j], p.mu[j], p.std[j])
    for lo, hi in R:
        Q += _interval_moments(lo, hi, q.mu[j], q.std[j], p.mu[j], p.std[j])
    return P, Q


def tis_center_truth(p: DiagGaussian, q: DiagGaussian, cap: float, epsrel: float = 1e-12) -> dict:
    """High-precision m_w = E_q[min(rho, cap) z] for D in {1, 2}; ordering [mu_1..mu_D, ls_1..ls_D].

    Uses q min(rho, c) = p on {rho < c} and c q on {rho >= c}; both pieces are Gaussian x polynomial on intervals.
    """
    D = p.dim
    if math.isinf(cap):
        return {"value": np.zeros(2 * D), "method": "exact (m_rho = E_p[z] = 0)", "error_estimate": 0.0}
    L = math.log(cap)
    if D == 1:
        P, Q = _dim_parts(p, q, 0, L)
        v = P[1:] + cap * Q[1:]
        return {"value": np.array([v[0], v[1]]), "method": "closed form (truncated Gaussian moments)",
                "error_estimate": 0.0}
    if D != 2:
        raise ValueError("high-precision truth only in 1-D / 2-D; use controlled Monte Carlo in higher dimensions")
    a1, b1, c1 = _logratio_coeffs(p, q, 0)
    a2, b2, c2 = _logratio_coeffs(p, q, 1)
    mp1, sp1, mq1, sq1 = p.mu[0], p.std[0], q.mu[0], q.std[0]

    def F(x: float) -> np.ndarray:
        l1 = a1 * x * x + b1 * x + c1
        P, Q = _dim_parts(p, q, 1, L - l1)
        p1 = INV_SQRT2PI / sp1 * math.exp(-0.5 * ((x - mp1) / sp1) ** 2)
        q1 = INV_SQRT2PI / sq1 * math.exp(-0.5 * ((x - mq1) / sq1) ** 2)
        W = p1 * P[0] + cap * q1 * Q[0]
        t = (x - mp1) / sp1
        return np.array([t / sp1 * W, p1 * P[1] + cap * q1 * Q[1], (t * t - 1.0) * W, p1 * P[2] + cap * q1 * Q[2]])

    # breakpoints in x where the inner region changes topology: l1(x) = K
    Ks = [L - c2] + ([L - c2 + b2 * b2 / (4.0 * a2)] if a2 != 0.0 else [])
    pts = {mp1, mq1}
    for K in Ks:
        for lo, hi in _quad_ge(a1, b1, c1 - K):
            pts.update(x for x in (lo, hi) if math.isfinite(x))
    width = 16.0 * max(sp1, sq1)
    lo, hi = min(mp1, mq1) - width, max(mp1, mq1) + width
    pts = sorted(x for x in pts if lo < x < hi)
    val, err = quad_vec(F, lo, hi, epsabs=1e-15, epsrel=epsrel, norm="max", points=pts or None, limit=20000)
    v = np.asarray(val)
    return {"value": np.array([v[0], v[1], v[2], v[3]]), "method": "iterated: inner closed form, outer quad_vec",
            "error_estimate": float(err), "breakpoints": pts}


def tis_center_gh(p: DiagGaussian, q: DiagGaussian, cap: float, n: int) -> np.ndarray:
    """Tensor Gauss-Hermite estimate of E_q[min(rho, cap) z] (n nodes per dim) - convergence study only."""
    u, w = gh_tensor(q, n)
    rho = np.exp(p.logpdf(u) - q.logpdf(u))
    return np.einsum("n,n,nk->k", w, np.minimum(rho, cap), score(p, u))


# ----------------------------------------------------------------------------
# Production Monte Carlo centres (estimators.gaussian_actor_terms)
# ----------------------------------------------------------------------------


def _rows(x: np.ndarray, n: int, grad: bool = False) -> torch.Tensor:
    t = torch.as_tensor(x, dtype=DT).expand(n, -1).clone()
    return t.requires_grad_(grad)


def draw_rollout_and_aux(seed: int, n_states: int, dim: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Executed-action noise from the 'rollout' stream and auxiliary noise from the independent 'aux' stream."""
    s = make_streams(seed)
    return s["rollout"].standard_normal((n_states, dim)), s["aux"].standard_normal((n_states, K, dim))


def mc_center(p: DiagGaussian, q: DiagGaussian, cap: float, K: int, mode: str, n_states: int, seed: int = 0,
              timing_reps: int = 3) -> dict:
    """Per-state centre estimates grad_theta C_w from the production TIS-SC surrogate (n_states iid states).

    Returns the estimates' mean, SE, variance (trace) and the wall time per state of the centre computation.
    """
    eps_u, eps_aux = draw_rollout_and_aux(seed, n_states, p.dim, K)
    mu_q, ls_q = _rows(q.mu, n_states), _rows(q.log_std, n_states)
    u = mu_q + ls_q.exp() * torch.as_tensor(eps_u)
    aux = torch.as_tensor(eps_aux)

    def run():
        mu, ls = _rows(p.mu, n_states, True), _rows(p.log_std, n_states, True)
        terms = gaussian_actor_terms(mu, ls, mu_q, ls_q, u, "tis", True, cap, aux, center_mode=mode)
        gm, gl = torch.autograd.grad(terms.correction.sum(), [mu, ls])
        return torch.cat([gm, gl], 1).numpy()

    est = run()
    secs = []
    for _ in range(timing_reps):
        t0 = time.perf_counter()
        run()
        secs.append(time.perf_counter() - t0)
    return {"mean": est.mean(0), "se": est.std(0, ddof=1) / math.sqrt(n_states),
            "var_trace": float(est.var(0, ddof=1).sum()), "var": est.var(0, ddof=1),
            "seconds_per_state": min(secs) / n_states, "aux_density_evals_per_state": 2 * K,
            "aux_bytes_per_state": int(K * p.dim * 8), "estimates": est}


def bare_center_seconds_per_state(p: DiagGaussian, q: DiagGaussian, n_states: int, reps: int = 3) -> float:
    """Cost of the analytic bare SC centre (no auxiliary draws) per state, for reference."""
    mu_q, ls_q = _rows(q.mu, n_states), _rows(q.log_std, n_states)
    u = mu_q.clone()
    secs = []
    for _ in range(reps):
        mu, ls = _rows(p.mu, n_states, True), _rows(p.log_std, n_states, True)
        t0 = time.perf_counter()
        terms = gaussian_actor_terms(mu, ls, mu_q, ls_q, u, "none", True)
        torch.autograd.grad(terms.correction.sum(), [mu, ls])
        secs.append(time.perf_counter() - t0)
    return min(secs) / n_states


def m_rho_q_quadrature(p: DiagGaussian, q: DiagGaussian, n: int = IS_NODES) -> np.ndarray:
    """m_rho = E_q[rho z] by the q-coordinate rule with rho explicit (the identity says it is E_p[z] = 0)."""
    U, W = q_coordinate_rule(p, q, n)
    tp = (U - p.mu[:, None]) / p.std[:, None]
    e1 = W.sum(1)  # E_{q_j}[rho_j] (= 1)
    rest = np.array([np.prod(np.delete(e1, j)) for j in range(p.dim)])
    return np.concatenate([(W * tp / p.std[:, None]).sum(1) * rest, (W * (tp**2 - 1.0)).sum(1) * rest])


def is_center_identity(p: DiagGaussian, q: DiagGaussian, n_states: int = 256, seed: int = 0) -> dict:
    """Exact IS: the production centre term is identically zero and IS SC == IS gradients bitwise.

    That part is true by construction of estimators.gaussian_actor_terms (it uses m_rho = 0 instead of an
    estimate); the identity itself is checked by m_rho = E_q[rho z] computed under q with rho explicit.
    """
    eps_u, _ = draw_rollout_and_aux(seed, n_states, p.dim, 1)
    mu_q, ls_q = _rows(q.mu, n_states), _rows(q.log_std, n_states)
    u = mu_q + ls_q.exp() * torch.as_tensor(eps_u)
    grads = {}
    for sc in (False, True):
        mu, ls = _rows(p.mu, n_states, True), _rows(p.log_std, n_states, True)
        terms = gaussian_actor_terms(mu, ls, mu_q, ls_q, u, "is", sc)
        grads[sc] = torch.cat(torch.autograd.grad(terms.surrogate.sum(), [mu, ls]), 1)
        if sc:
            corr_abs = float(terms.correction.abs().max())
            corr_has_grad = bool(terms.correction.requires_grad)
    m_rho = m_rho_q_quadrature(p, q)
    return {"correction_max_abs": corr_abs, "correction_requires_grad": corr_has_grad,
            "is_sc_minus_is_max_abs": float((grads[True] - grads[False]).abs().max()),
            "m_rho_q_quadrature_max_abs": float(np.abs(m_rho).max()),
            "m_1_max_abs": float(np.abs(center_analytic(p, q)).max())}


def executed_action_center_control(p: DiagGaussian, q: DiagGaussian, cap: float, n_states: int = 512,
                                   seed: int = 0) -> dict:
    """Negative control: the executed action as the *only* centre sample (K = 1, reused draw).

    direct: C = w(u) log p(u) cancels the main term, so the actor update is exactly zero (up to rounding).
    cv:     the update becomes z - m_1, i.e. the TIS weights vanish (bare SC).  Independent aux draws do neither.
    """
    eps_u, eps_aux = draw_rollout_and_aux(seed, n_states, p.dim, 16)
    mu_q, ls_q = _rows(q.mu, n_states), _rows(q.log_std, n_states)
    u = mu_q + ls_q.exp() * torch.as_tensor(eps_u)
    reused = torch.as_tensor(eps_u)[:, None, :]

    def update(weight, sc, aux, mode="cv"):
        mu, ls = _rows(p.mu, n_states, True), _rows(p.log_std, n_states, True)
        terms = gaussian_actor_terms(mu, ls, mu_q, ls_q, u, weight, sc, cap, aux, center_mode=mode)
        return torch.cat(torch.autograd.grad(terms.surrogate.sum(), [mu, ls]), 1)

    proper = update("tis", True, torch.as_tensor(eps_aux))
    direct_reused = update("tis", True, reused, "direct")
    cv_reused = update("tis", True, reused, "cv")
    bare_sc = update("none", True, None)
    return {"proper_update_rms": float(proper.pow(2).sum(1).mean().sqrt()),
            "direct_reused_update_max_abs": float(direct_reused.abs().max()),
            "cv_reused_minus_bare_sc_max_abs": float((cv_reused - bare_sc).abs().max()),
            "cv_reused_minus_proper_rms": float((cv_reused - proper).pow(2).sum(1).mean().sqrt())}


def aux_stream_independence(seed: int, n_states: int, dim: int, Ks=(4, 16, 64)) -> dict:
    """Changing K must not change the rollout draws; aux draws are uncorrelated with them."""
    base, _ = draw_rollout_and_aux(seed, n_states, dim, Ks[0])
    same, corr_z, equal = True, 0.0, 0
    for K in Ks:
        roll, aux = draw_rollout_and_aux(seed, n_states, dim, K)
        same &= bool(np.array_equal(roll, base))
        x, y = roll.ravel(), aux[:, 0, :].ravel()
        corr_z = max(corr_z, abs(float(np.corrcoef(x, y)[0, 1])) * math.sqrt(len(x)))
        equal += int(np.isclose(aux, roll[:, None, :], rtol=0, atol=1e-15).all(-1).sum())
    return {"rollout_draws_unchanged_by_K": same, "max_abs_corr_z": corr_z, "aux_equal_to_executed": equal}


# ----------------------------------------------------------------------------
# Suite
# ----------------------------------------------------------------------------


def gaussian_suite(out_dir: Path, cfg: dict) -> dict:
    """Gaussian centre / quadratic-bandit oracle; writes gaussian_center_variance.png and results.json.

    cfg follows experiment_plan.yaml `oracles.gaussian` (dims, aux_k); optional: caps, n_states, seed, mismatch
    ({name: [mean_shift_in_sigma_p, log_std_shift]}), gh_nodes, k_ref.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    dims = [int(d) for d in cfg["dims"]]
    Ks = sorted(int(k) for k in cfg["aux_k"])
    caps = [float(c) for c in cfg.get("caps", [2.0])]
    n_states = int(cfg.get("n_states", 8192))
    seed = int(cfg.get("seed", 0))
    mism = {k: tuple(map(float, v)) for k, v in cfg.get("mismatch", DEFAULT_MISMATCH).items()}
    gh_nodes = [int(n) for n in cfg.get("gh_nodes", [8, 16, 32, 64, 128])]
    k_ref = int(cfg.get("k_ref", 1024))
    checks, findings, recs, truth_recs, problems = {}, [], [], [], []
    errs = {"grad_analytic_vs_autograd": 0.0, "grad_analytic_vs_score_quadrature": 0.0,
            "center_autograd_vs_analytic": 0.0, "center_fd_vs_analytic": 0.0, "center_quadrature_vs_analytic": 0.0,
            "cond_decomposition": 0.0, "centered_minus_cov": 0.0, "is_minus_gstar": 0.0}
    max_z, ratio_dev = 0.0, 0.0
    for D in dims:
        bandit = random_quadratic_bandit(D, seed, offset=float(cfg.get("offset", 0.0)))
        p = random_learner(D, seed)
        g_star = analytic_gradient(bandit, p)
        errs["grad_analytic_vs_autograd"] = max(errs["grad_analytic_vs_autograd"],
                                                float(np.abs(autograd_gradient(bandit, p) - g_star).max()))
        errs["grad_analytic_vs_score_quadrature"] = max(errs["grad_analytic_vs_score_quadrature"], float(
            np.abs(expected_update(bandit, p, p, "pg") - g_star).max()))
        for mname, (dm, dls) in mism.items():
            q = mismatched_behavior(p, dm, dls)
            m1 = center_analytic(p, q)
            errs["center_autograd_vs_analytic"] = max(errs["center_autograd_vs_analytic"],
                                                      float(np.abs(center_autograd(p, q) - m1).max()))
            errs["center_fd_vs_analytic"] = max(errs["center_fd_vs_analytic"],
                                                float(np.abs(center_finite_difference(p, q) - m1).max()))
            errs["center_quadrature_vs_analytic"] = max(errs["center_quadrature_vs_analytic"],
                                                        float(np.abs(center_quadrature(p, q) - m1).max()))
            for b in (0.0, bandit.value(q), bandit.value(p), bandit.value(q) + 1.0):
                ci = conditional_identity_gaussian(bandit, p, q, b)
                errs["cond_decomposition"] = max(errs["cond_decomposition"], ci["decomposition_error"])
                errs["centered_minus_cov"] = max(errs["centered_minus_cov"], ci["centered_minus_cov_error"])
                errs["is_minus_gstar"] = max(errs["is_minus_gstar"],
                                             float(np.abs(expected_update(bandit, p, q, "is", b) - g_star).max()))
            exp_upd = {}
            for kind in ("pg", "sc", "is"):
                for bl, b in (("none", 0.0), ("vq", bandit.value(q))):
                    g = expected_update(bandit, p, q, kind, b)
                    exp_upd[f"{kind}_{bl}"] = {"bias_norm": float(np.linalg.norm(g - g_star)),
                                               "cosine": _cos(g, g_star)}
            base = {"dim": D, "mismatch": mname, "mean_shift": dm, "log_std_shift": dls, "kl_q_p": kl_qp(q, p),
                    "kl_p_q": kl_qp(p, q), "g_star_norm": float(np.linalg.norm(g_star)), "m1_norm": float(
                        np.linalg.norm(m1)), "expected_updates": exp_upd}
            for cap in caps:
                truth, conv = None, []
                if D <= 2:
                    tr = tis_center_truth(p, q, cap)
                    truth = tr["value"]
                    tr_lo = tis_center_truth(p, q, cap, epsrel=1e-9)["value"] if D == 2 else truth
                    conv = [{"nodes_per_dim": n, "max_abs_error": float(np.abs(tis_center_gh(p, q, cap, n) - truth).max())}
                            for n in gh_nodes if n**D <= 300_000]
                    base_tr = {"truth": truth}
                    truth_recs.append({"dim": D, "mismatch": mname, "cap": cap, "truth": truth, "method": tr["method"],
                                       "error_estimate": tr["error_estimate"],
                                       "epsrel_1e-9_vs_1e-12": float(np.abs(tr_lo - truth).max()),
                                       "gh_convergence": conv})
                else:
                    ref = mc_center(p, q, cap, k_ref, "cv", max(512, n_states // 8), seed + 7919, timing_reps=1)
                    base_tr = {"truth": None, "reference_mc": {"K": k_ref, "mean": ref["mean"], "se": ref["se"]}}
                runs = {}
                for K in Ks:
                    for mode in MODES:
                        r = mc_center(p, q, cap, K, mode, n_states, seed)
                        rec = {**base, **base_tr, "cap": cap,
                               "K": K, "mode": mode, "mean": r["mean"], "se": r["se"], "var_trace": r["var_trace"],
                               "var_trace_x_K": r["var_trace"] * K, "seconds_per_state": r["seconds_per_state"],
                               "aux_density_evals_per_state": r["aux_density_evals_per_state"],
                               "aux_bytes_per_state": r["aux_bytes_per_state"], "n_states": n_states}
                        if truth is not None:
                            z = np.abs(r["mean"] - truth) / r["se"]
                            rec["max_abs_z_vs_truth"] = float(z.max())
                            max_z = max(max_z, rec["max_abs_z_vs_truth"])
                            if rec["max_abs_z_vs_truth"] > 5:
                                problems.append(f"D={D} {mname} cap={cap} K={K} {mode}: |z|={z.max():.2f}")
                        else:
                            ref_m, ref_se = base_tr["reference_mc"]["mean"], base_tr["reference_mc"]["se"]
                            rec["max_abs_z_vs_reference"] = float(
                                (np.abs(r["mean"] - ref_m) / np.sqrt(r["se"] ** 2 + ref_se**2)).max())
                        runs[(K, mode)] = (r, rec)
                        recs.append(rec)
                for K in Ks:
                    rc, rd = runs[(K, "cv")][0], runs[(K, "direct")][0]
                    zdiff = float((np.abs(rc["mean"] - rd["mean"]) / np.sqrt(rc["se"] ** 2 + rd["se"] ** 2)).max())
                    for mode in MODES:
                        runs[(K, mode)][1].update(var_ratio_cv_over_direct=rc["var_trace"] / rd["var_trace"]
                                                  if rd["var_trace"] > 0 else float("nan"),
                                                  max_abs_z_cv_vs_direct=zdiff)
                    max_z = max(max_z, zdiff)
                    if zdiff > 5:
                        problems.append(f"D={D} {mname} cap={cap} K={K}: cv vs direct |z|={zdiff:.2f}")
                for mode in MODES:
                    vk = [runs[(K, mode)][0]["var_trace"] * K for K in Ks]
                    if vk[0] > 0:
                        ratio_dev = max(ratio_dev, max(abs(v / vk[0] - 1.0) for v in vk))
        recs.append({"dim": D, "bare_center_seconds_per_state": bare_center_seconds_per_state(
            p, mismatched_behavior(p, *mism[next(iter(mism))]), n_states), "kind": "bare_cost"})

    # exact IS, negative control and stream independence (smallest and largest dimension)
    special = {}
    for D in sorted({min(dims), max(dims)}):
        p = random_learner(D, seed)
        q = mismatched_behavior(p, *mism[list(mism)[-1]])
        special[f"is_identity_D{D}"] = is_center_identity(p, q, seed=seed)
        special[f"executed_action_control_D{D}"] = executed_action_center_control(p, q, caps[0], seed=seed)
        special[f"aux_independence_D{D}"] = aux_stream_independence(seed, 4096, D, Ks)
    sep = _separable_truth_check(seed, caps[0])
    special["separable_2d_vs_1d"] = sep

    for k, v in errs.items():
        checks[f"identity_{k}"] = v < (1e-7 if k == "center_fd_vs_analytic" else 1e-10)
    errs["max_abs_z"] = max_z
    checks["mc_centers_unbiased_5se"] = max_z < 5.0
    checks["variance_scales_as_1_over_K"] = ratio_dev < 0.25
    errs["var_x_K_max_rel_dev"] = ratio_dev
    is_ids = [v for k, v in special.items() if k.startswith("is_identity")]
    # the production surrogate hard-codes the IS centre as zero: a contract check, not evidence for the identity
    checks["is_center_production_zero_by_construction"] = all(
        v["correction_max_abs"] == 0.0 and v["is_sc_minus_is_max_abs"] == 0.0 and not v["correction_requires_grad"]
        for v in is_ids)
    errs["m_rho_q_quadrature"] = max(v["m_rho_q_quadrature_max_abs"] for v in is_ids)
    checks["identity_m_rho_zero_q_quadrature"] = errs["m_rho_q_quadrature"] < 1e-12
    checks["executed_action_negative_control"] = all(
        v["direct_reused_update_max_abs"] < 1e-12 * max(1.0, v["proper_update_rms"])
        and v["cv_reused_minus_bare_sc_max_abs"] < 1e-12 for k, v in special.items() if k.startswith("executed"))
    checks["aux_stream_independent"] = all(v["rollout_draws_unchanged_by_K"] and v["aux_equal_to_executed"] == 0
                                           and v["max_abs_corr_z"] < 5 for k, v in special.items()
                                           if k.startswith("aux_"))
    checks["truth_2d_matches_1d_when_separable"] = sep["max_abs_error"] < 1e-10
    checks["truth_quadrature_converged"] = all(r["epsrel_1e-9_vs_1e-12"] < 1e-8 for r in truth_recs)
    findings += problems
    findings += _gauss_findings(recs, Ks)
    fig = _fig_variance(recs, out_dir / "gaussian_center_variance.png", Ks, caps[0], list(mism)[-1])
    results = to_jsonable({
        "note": "Exact/quadrature float64 checks and controlled Monte Carlo of the Gaussian centres; not RL training.",
        "config": {"dims": dims, "aux_k": Ks, "caps": caps, "n_states": n_states, "seed": seed,
                   "mismatch": {k: list(v) for k, v in mism.items()}, "gh_nodes": gh_nodes, "k_ref": k_ref},
        "checks": checks, "findings": findings, "identity_max_errors": errs, "records": recs, "truths": truth_recs,
        "special": special,
        "figures": {"gaussian_center_variance": fig}, "timing_seconds": {"total": time.time() - t_start},
    })
    write_json(out_dir / "results.json", results)
    return results


def _separable_truth_check(seed: int, cap: float) -> dict:
    """2-D truth with identical p, q in dim 2 must equal the 1-D truth for dim 1 (dim-2 components 0)."""
    p1 = random_learner(1, seed)
    q1 = mismatched_behavior(p1, 0.7, -0.25)  # narrower behavior: the cap binds, so the check is non-trivial
    p2 = DiagGaussian(np.r_[p1.mu, 0.3], np.r_[p1.log_std, -0.2])
    q2 = DiagGaussian(np.r_[q1.mu, 0.3], np.r_[q1.log_std, -0.2])
    t1 = tis_center_truth(p1, q1, cap)["value"]
    t2 = tis_center_truth(p2, q2, cap)["value"]
    expect = np.array([t1[0], 0.0, t1[1], 0.0])
    return {"truth_1d": t1, "truth_2d": t2, "max_abs_error": float(np.abs(t2 - expect).max())}


def _cos(a: np.ndarray, b: np.ndarray, tiny: float = 1e-12) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(a @ b / (na * nb)) if na >= tiny and nb >= tiny else float("nan")


def _gauss_findings(recs, Ks) -> list[str]:
    out = []
    mc = [r for r in recs if "mode" in r]
    for D in sorted({r["dim"] for r in mc}):
        x = [r for r in mc if r["dim"] == D and r["mismatch"] == "both" and r["K"] == Ks[len(Ks) // 2]]
        cv = next((r for r in x if r["mode"] == "cv"), None)
        if cv:
            out.append(f"D={D}, mean+var mismatch (KL={cv['kl_q_p']:.3g}), K={cv['K']}: var(cv)/var(direct) = "
                       f"{cv['var_ratio_cv_over_direct']:.3g}, {1e6 * cv['seconds_per_state']:.2f} us/state.")
    return out


def _fig_variance(recs, path: Path, Ks, cap: float, mism: str) -> str:
    from . import plotting

    plotting.apply_style()
    import matplotlib.pyplot as plt

    mc = [r for r in recs if "mode" in r and r["cap"] == cap and r["mismatch"] == mism]
    dims = sorted({r["dim"] for r in mc})
    colors = {"cv": "#2a78d6", "direct": "#eb6834"}
    fig, axes = plt.subplots(2, len(dims), figsize=(4.2 * len(dims), 7), constrained_layout=True, squeeze=False)
    for j, D in enumerate(dims):
        for mode in MODES:
            rs = sorted([r for r in mc if r["dim"] == D and r["mode"] == mode], key=lambda r: r["K"])
            ks = [r["K"] for r in rs]
            axes[0, j].plot(ks, [r["var_trace"] for r in rs], marker="o", ms=5, color=colors[mode],
                            label=f"{mode}: analytic m_1 + mean (w-1)z" if mode == "cv" else "direct: mean w z")
            axes[0, j].plot(ks, [rs[0]["var_trace"] * rs[0]["K"] / k for k in ks], lw=1, ls=":",
                            color=colors[mode])
            axes[1, j].plot(ks, [1e6 * r["seconds_per_state"] for r in rs], marker="o", ms=5, color=colors[mode],
                            label=mode)
        bare = [r for r in recs if r.get("kind") == "bare_cost" and r["dim"] == D]
        if bare:
            axes[1, j].axhline(1e6 * bare[0]["bare_center_seconds_per_state"], color=plotting.TEXT2, lw=1,
                               label="bare SC (analytic, K=0)")
        kl = next(r["kl_q_p"] for r in mc if r["dim"] == D)
        for i in range(2):
            axes[i, j].set_xscale("log", base=2)
            axes[i, j].set_xticks(Ks, [str(k) for k in Ks])
            axes[i, j].set_xlabel("auxiliary samples K")
        axes[0, j].set_yscale("log")
        axes[0, j].set_title(f"D={D}, KL(q||p)={kl:.3g}: centre-estimate variance")
        axes[0, j].set_ylabel("tr Var of per-state centre estimate")
        axes[1, j].set_title(f"D={D}: compute per state (fwd + bwd)")
        axes[1, j].set_ylabel("microseconds per state")
    axes[0, 0].legend(loc="best", title="dotted: 1/K from smallest K", title_fontsize=7)
    axes[1, 0].legend(loc="best")
    fig.suptitle(f"Gaussian TIS-SC weighted centre (cap {cap:g}, '{mism}' mismatch): variance and cost vs K",
                 color=plotting.TEXT)
    fig.savefig(path)
    plt.close(fig)
    return str(path)
