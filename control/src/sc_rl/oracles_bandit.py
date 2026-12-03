"""Exact categorical-bandit oracles (PROPOSAL.md sections 2, 3, 5.1, 6.1/6.2, 7, 10.1, 11).

Everything is float64 and exact: expectations enumerate every (context, action)
pair under the behavior q and add the analytic reward-noise variance.  Sampling
is used only where a function says so (group sizes too large to enumerate,
Adam warm-up).  Per-sample updates are autograd gradients of the *production*
surrogate ``estimators.categorical_actor_terms``, so the oracle validates the
exact loss the trainers use:

    update(c, a, y) = -grad_theta[-(y - b(c)) surrogate(c, a)] = (y - b(c)) (w_a z_a - [sc] m_w(c)).

In a one-step bandit d^p = d^q = d (the context law does not depend on the
policy) and Q^p = Q^q = r, so the three targets of PROPOSAL 6.1 coincide with
g* = sum_c d(c) sum_a p(a|c) r(c,a) z(c,a); only *action* mismatch is probed.
State-occupancy and return mismatch live in the finite-MDP oracle.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.special import gammaln

from .diagnostics import cosine
from .estimators import categorical_actor_terms, categorical_kl
from .utils import to_jsonable, write_json

DT = torch.float64
TINY = 1e-12
BASELINES = ("none", "global", "vq", "vp", "vq_err")
OPTIMIZERS = ("raw", "sgd", "adam_zero_state", "adam_frozen_state", "npg")
GROUP_KINDS = ("mean", "loo", "corrected")
QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)

# PROPOSAL section 3 fixed three-action counterexample (inputs only; outputs are computed).
COUNTEREXAMPLE_R = (0.0, 1.0, 2.0)
COUNTEREXAMPLE_P = (0.01, 0.50, 0.49)
COUNTEREXAMPLE_Q = (0.49, 0.50, 0.01)


# ----------------------------------------------------------------------------
# Problem, parametrizations, estimators
# ----------------------------------------------------------------------------


@dataclass
class Bandit:
    """C contexts x A actions: mean reward r[c, a], context law d(c), additive N(0, sigma_r^2) reward noise."""

    r: np.ndarray
    d: np.ndarray | None = None
    sigma_r: float = 0.0

    def __post_init__(self):
        self.r = np.atleast_2d(np.asarray(self.r, dtype=np.float64))
        C = self.r.shape[0]
        self.d = np.full(C, 1.0 / C) if self.d is None else np.asarray(self.d, dtype=np.float64)
        if self.d.shape != (C,) or (self.d <= 0).any() or abs(self.d.sum() - 1.0) > 1e-12:
            raise ValueError("context distribution d must be positive and sum to 1")
        if self.sigma_r < 0:
            raise ValueError("sigma_r must be >= 0")

    @property
    def n_contexts(self) -> int:
        return self.r.shape[0]

    @property
    def n_actions(self) -> int:
        return self.r.shape[1]


class TabularParam:
    """theta (flattened [C, A]) are the logits of each context: no parameter sharing."""

    name = "tabular"

    def __init__(self, n_contexts: int, n_actions: int):
        self.n_contexts, self.n_actions = n_contexts, n_actions
        self.n_params = n_contexts * n_actions

    def logits(self, theta: torch.Tensor) -> torch.Tensor:
        return theta.reshape(self.n_contexts, self.n_actions)


class SharedLinearParam:
    """logits[c, a] = phi[c, a] . theta with one theta shared by all contexts (cross-context gradient conflicts)."""

    name = "shared_linear"

    def __init__(self, features: np.ndarray):
        self.phi = torch.as_tensor(np.asarray(features, dtype=np.float64))
        self.n_contexts, self.n_actions, self.n_params = self.phi.shape

    def logits(self, theta: torch.Tensor) -> torch.Tensor:
        return torch.einsum("caf,f->ca", self.phi, theta)


@dataclass(frozen=True)
class Estimator:
    """One actor update rule.  acer=True: TIS(cap) plus the ACER truncation-correction component."""

    name: str
    weight: str = "none"   # none | tis | is
    sc: bool = False
    cap: float = 2.0
    acer: bool = False

    @property
    def label(self) -> str:
        return f"{self.name}(c={self.cap:g})" if self.weight == "tis" else self.name

    def uncentered(self) -> "Estimator":
        return Estimator(self.name.replace("_sc", "").replace("sc", "pg") if self.sc else self.name,
                         self.weight, False, self.cap)

    def key(self) -> tuple:
        return self.weight, self.sc, (self.cap if self.weight == "tis" else None)


PG = Estimator("pg")
SC = Estimator("sc", sc=True)
IS = Estimator("is", "is")
IS_SC = Estimator("is_sc", "is", True)


def tis(cap: float = 2.0, sc: bool = False) -> Estimator:
    return Estimator("tis_sc" if sc else "tis", "tis", sc, float(cap))


def acer(cap: float = 2.0) -> Estimator:
    """ACER truncation-correction component: E_q[min(rho,c) A z] + E_p[(1 - c/rho)_+ A z] with oracle A."""
    return Estimator("acer", "tis", False, float(cap), acer=True)


def standard_estimators(caps=(2.0,)) -> list[Estimator]:
    out = [PG, SC, IS, IS_SC]
    for c in caps:
        out += [tis(c), tis(c, sc=True), acer(c)]
    return out


# ----------------------------------------------------------------------------
# Policy quantities (autograd, float64)
# ----------------------------------------------------------------------------


def log_policy(param, theta: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(param.logits(theta), dim=-1)


def expected_return(bandit: Bandit, param, theta: torch.Tensor) -> torch.Tensor:
    """J(theta) = sum_c d(c) sum_a p(a|c) r(c, a)."""
    p = log_policy(param, theta).exp()
    return (torch.as_tensor(bandit.d)[:, None] * p * torch.as_tensor(bandit.r)).sum()


def _jacobian(fn, theta: torch.Tensor) -> np.ndarray:
    """d fn(theta) / d theta as [*out_shape, P] (one batched backward pass)."""
    th = theta.detach().clone().to(DT).requires_grad_(True)
    out = fn(th)
    flat = out.reshape(-1)
    try:
        (jac,) = torch.autograd.grad(flat, th, grad_outputs=torch.eye(flat.numel(), dtype=DT),
                                     is_grads_batched=True)
    except RuntimeError:  # an op without a batching rule: row-wise backward
        jac = torch.stack([torch.autograd.grad(flat[i], th, retain_graph=True)[0] for i in range(flat.numel())])
    return jac.reshape(*out.shape, th.numel()).detach().numpy()


def surrogate_jacobian(param, theta: torch.Tensor, logq: np.ndarray, est: Estimator) -> np.ndarray:
    """S[c, a] = grad_theta of the production surrogate for the sample (c, a); zero where q(a|c) = 0 (never drawn)."""
    logq = np.asarray(logq, dtype=np.float64)
    cc, aa = np.nonzero(np.exp(logq) > 0)
    cc_t, aa_t = torch.as_tensor(cc), torch.as_tensor(aa)
    logq_rows = torch.as_tensor(logq[cc])

    def fn(th):
        logp = log_policy(param, th)
        return categorical_actor_terms(logp[cc_t], logq_rows, aa_t, est.weight, est.sc, est.cap).surrogate

    rows = _jacobian(fn, theta)
    S = np.zeros(logq.shape + (rows.shape[-1],))
    S[cc, aa] = rows
    return S


class FrozenPair:
    """A frozen (learner p_theta, behavior q) pair with cached scores and production per-sample gradients."""

    def __init__(self, bandit: Bandit, param, theta: torch.Tensor, logq: np.ndarray):
        self.bandit, self.param = bandit, param
        self.theta = torch.as_tensor(theta, dtype=DT).detach().clone().reshape(-1)
        self.logq = np.asarray(logq, dtype=np.float64).reshape(bandit.n_contexts, bandit.n_actions)
        if not np.allclose(np.exp(self.logq).sum(-1), 1.0, atol=1e-12):
            raise ValueError("behavior rows must be normalized")
        with torch.no_grad():
            self.logp = log_policy(param, self.theta).numpy()
        self.p = np.exp(self.logp)
        self.q = np.exp(self.logq)
        self.d = bandit.d
        self.Z = _jacobian(lambda th: log_policy(param, th), self.theta)  # [C, A, P] scores
        th = self.theta.clone().requires_grad_(True)
        (g,) = torch.autograd.grad(expected_return(bandit, param, th), th)
        self.g_star = g.numpy()
        self.J = float(expected_return(bandit, param, self.theta))
        self._S: dict = {}

    @property
    def n_params(self) -> int:
        return self.theta.numel()

    def S(self, est: Estimator) -> np.ndarray:
        k = est.key()
        if k not in self._S:
            self._S[k] = surrogate_jacobian(self.param, self.theta, self.logq, est)
        return self._S[k]

    def J_at(self, theta: torch.Tensor | np.ndarray) -> float:
        with torch.no_grad():
            return float(expected_return(self.bandit, self.param, torch.as_tensor(theta, dtype=DT)))

    def ratio(self) -> np.ndarray:
        """rho = p / q, +inf where q = 0 (explicit support gap, no epsilon)."""
        return np.divide(self.p, self.q, out=np.full_like(self.p, np.inf), where=self.q > 0)

    def weights(self, est: Estimator) -> np.ndarray:
        rho = self.ratio()
        if est.weight == "none":
            return np.ones_like(rho)
        if est.weight == "tis":
            return np.minimum(rho, est.cap)
        if est.weight == "is":
            return rho
        raise ValueError(est.weight)

    def m_w(self, est: Estimator) -> np.ndarray:
        """m_w(c) = E_{a~q}[w z] from the scores (independent of the production loss). [C, P]"""
        qw = np.where(self.q > 0, self.q * self.weights(est), 0.0)
        return np.einsum("ca,cap->cp", qw, self.Z)

    def vq(self) -> np.ndarray:
        return (self.q * self.bandit.r).sum(-1)

    def vp(self) -> np.ndarray:
        return (self.p * self.bandit.r).sum(-1)

    def support_gap(self) -> np.ndarray:
        return np.where(self.q > 0, 0.0, self.p).sum(-1)

    def fisher(self) -> np.ndarray:
        """Context-weighted Fisher F = sum_c d(c) E_p[z z^T]."""
        return np.einsum("c,ca,cap,caq->pq", self.d, self.p, self.Z, self.Z)

    def acer_correction(self, cap: float, adv: np.ndarray) -> np.ndarray:
        """K(c) = E_p[(1 - c/rho)_+ A z] with oracle A for every action (rho = inf where q = 0 -> weight 1). [C, P]"""
        if math.isinf(cap):
            coef = np.zeros_like(self.p)
        else:
            coef = np.clip(1.0 - cap / self.ratio(), 0.0, None)
        return np.einsum("ca,ca,ca,cap->cp", self.p, coef, adv, self.Z)


# ----------------------------------------------------------------------------
# Baselines and exact moments
# ----------------------------------------------------------------------------


def default_error_direction(d: np.ndarray) -> np.ndarray:
    """Fixed context-error direction e(c): d-weighted mean 0 and RMS 1 (C = 1: a constant offset e = 1)."""
    if len(d) == 1:
        return np.ones(1)
    e = np.linspace(-1.0, 1.0, len(d))
    e = e - d @ e
    return e / math.sqrt(d @ e**2)


def baseline_values(pair: FrozenPair, kind: str, offset: float = 0.0, eps: float = 0.0,
                    err_dir: np.ndarray | None = None) -> np.ndarray:
    """b(c) for none | global | vq | vp | vq_err (rewards shifted by an action-independent offset)."""
    vq = pair.vq() + offset
    if kind == "none":
        return np.zeros_like(vq)
    if kind == "global":
        return np.full_like(vq, pair.d @ vq)
    if kind == "vq":
        return vq
    if kind == "vp":
        return pair.vp() + offset
    if kind == "vq_err":
        e = default_error_direction(pair.d) if err_dir is None else np.asarray(err_dir, dtype=np.float64)
        return vq + eps * e
    raise ValueError(f"unknown baseline {kind!r}")


def advantage(pair: FrozenPair, b: np.ndarray, offset: float = 0.0) -> np.ndarray:
    """Noise-free oracle advantage A(c, a) = r(c, a) + offset - b(c)."""
    return pair.bandit.r + offset - np.asarray(b)[:, None]


def per_sample_updates(pair: FrozenPair, est: Estimator, b: np.ndarray, offset: float = 0.0) -> np.ndarray:
    """U[c, a] = A(c, a) S[c, a] (+ ACER context term): the update for sample (c, a) with zero reward noise."""
    A = advantage(pair, b, offset)
    U = A[..., None] * pair.S(est)
    if est.acer:
        U = U + pair.acer_correction(est.cap, A)[:, None, :]
    return U


def update_moments(pair: FrozenPair, est: Estimator, b: np.ndarray, offset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Exact mean [P] and per-sample covariance [P, P] of the update with (c, a) ~ d x q and reward noise."""
    pi = pair.d[:, None] * pair.q
    U = per_sample_updates(pair, est, b, offset)
    S = pair.S(est)
    mean = np.einsum("ca,cap->p", pi, U)
    second = np.einsum("ca,cap,caq->pq", pi, U, U)
    if pair.bandit.sigma_r > 0:
        second = second + pair.bandit.sigma_r**2 * np.einsum("ca,cap,caq->pq", pi, S, S)
    return mean, second - np.outer(mean, mean)


def population_loss_gradient(pair: FrozenPair, est: Estimator, b: np.ndarray, offset: float = 0.0) -> np.ndarray:
    """-grad of the population production loss sum_{c,a} d q sg(A) * (-surrogate): the expected update (non-ACER)."""
    if est.acer:
        raise ValueError("the ACER component is not a categorical_actor_terms surrogate")
    cc, aa = np.nonzero(pair.q > 0)
    coef = torch.as_tensor((pair.d[:, None] * pair.q * advantage(pair, b, offset))[cc, aa])
    th = pair.theta.clone().requires_grad_(True)
    logp = log_policy(pair.param, th)
    terms = categorical_actor_terms(logp[torch.as_tensor(cc)], torch.as_tensor(pair.logq[cc]), torch.as_tensor(aa),
                                    est.weight, est.sc, est.cap)
    loss = -(coef * terms.surrogate).sum()
    (g,) = torch.autograd.grad(loss, th)
    return -g.numpy()


def analyze(pair: FrozenPair, est: Estimator, baseline: str = "none", offset: float = 0.0, eps: float = 0.0,
            batch_size: int = 1, err_dir: np.ndarray | None = None) -> dict:
    """Exact bias / variance / MSE / angle of one estimator vs g*, plus the 10.1 SC diagnostics."""
    b = baseline_values(pair, baseline, offset, eps, err_dir)
    mean, cov = update_moments(pair, est, b, offset)
    g = pair.g_star
    bias = mean - g
    var_s = float(np.trace(cov))
    g_norm = float(np.linalg.norm(g))
    rec = {
        "estimator": est.label, "family": est.name, "weight": est.weight, "sc": est.sc,
        "cap": est.cap if est.weight == "tis" else None, "baseline": baseline, "offset": offset, "eps": eps,
        "batch_size": batch_size, "g_star_norm": g_norm, "mean_norm": float(np.linalg.norm(mean)),
        "bias_norm": float(np.linalg.norm(bias)),
        "rel_bias": float(np.linalg.norm(bias) / g_norm) if g_norm >= TINY else float("nan"),
        "var_sample": var_s, "var_batch": var_s / batch_size,
        "mse": float(bias @ bias + var_s / batch_size), "dot": float(g @ mean), "cosine": cosine(mean, g, TINY),
    }
    # weighted-score centre, baseline residual and drift (PROPOSAL 2.3 / 10.1)
    w_est = Estimator("tis", "tis", cap=est.cap) if est.acer else est
    m = pair.m_w(w_est)
    resid = pair.vq() + offset - b
    drift = np.einsum("c,c,cp->p", pair.d, resid, m)
    rec.update(wscore_center_norm=float(pair.d @ np.linalg.norm(m, axis=1)),
               baseline_residual_rms=float(math.sqrt(pair.d @ resid**2)), drift_norm=float(np.linalg.norm(drift)))
    if est.sc:
        raw_mean, _ = update_moments(pair, est.uncentered(), b, offset)
        corr = mean - raw_mean  # what centering adds to the raw expected update (= -drift)
        pi = pair.d[:, None] * pair.q
        a2 = advantage(pair, b, offset) ** 2 + pair.bandit.sigma_r**2
        raw_rms = math.sqrt(np.einsum("ca,ca,cap->", pi, a2, pair.S(est.uncentered()) ** 2))
        corr_rms = math.sqrt(np.einsum("ca,ca,cp->", pi, a2, m**2))
        rec.update(sc_correction_norm=float(np.linalg.norm(corr)), sc_correction_cos_raw=cosine(corr, raw_mean, TINY),
                   sc_correction_minus_drift_err=float(np.linalg.norm(corr + drift)),
                   raw_term_rms=raw_rms, sc_correction_rms=corr_rms)
    if est.acer:
        is_mean, _ = update_moments(pair, IS, b, offset)
        rec["acer_minus_is_norm"] = float(np.linalg.norm(mean - is_mean))
    return rec


def conditional_baseline_decomposition(pair: FrozenPair, weight: str, cap: float, b: np.ndarray,
                                       offset: float = 0.0) -> dict:
    """Per-context check of E_q[(G-b) w z|c] = Cov_q(G, wz|c) + (V^q - b) m_w and E_q[(G-b)(wz - m_w)|c] = Cov.

    lhs / centered come from the production per-sample gradients; cov and drift from the scores directly.
    """
    raw, cen = Estimator("raw", weight, False, cap), Estimator("cen", weight, True, cap)
    A = advantage(pair, b, offset)
    lhs = np.einsum("ca,ca,cap->cp", pair.q, A, pair.S(raw))
    centered = np.einsum("ca,ca,cap->cp", pair.q, A, pair.S(cen))
    w = np.where(pair.q > 0, pair.weights(raw), 0.0)
    wz = w[..., None] * pair.Z
    m = pair.m_w(raw)
    G_c = pair.bandit.r + offset - (pair.vq() + offset)[:, None]
    cov = np.einsum("ca,ca,cap->cp", pair.q, G_c, wz - m[:, None, :])
    drift = (pair.vq() + offset - np.asarray(b))[:, None] * m
    return {"lhs": lhs, "centered": centered, "cov": cov, "drift": drift,
            "decomposition_error": float(np.abs(lhs - cov - drift).max()),
            "centered_minus_cov_error": float(np.abs(centered - cov).max())}


def ratio_diagnostics(pair: FrozenPair, cap: float = 2.0) -> dict:
    """ESS (raw and clipped), clipped mass, ratio quantiles under d x q, KLs and the explicit support gap."""
    pi = (pair.d[:, None] * pair.q).ravel()
    rho = pair.ratio().ravel()
    on = pi > 0
    pi, rho = pi[on], rho[on]
    w = np.minimum(rho, cap)
    order = np.argsort(rho)
    cdf = np.cumsum(pi[order])
    qs = {f"rho_q{int(round(100 * t)):02d}": float(rho[order][min(np.searchsorted(cdf, t), len(cdf) - 1)])
          for t in QUANTILES}
    with torch.no_grad():
        lp, lq = torch.as_tensor(pair.logp), torch.as_tensor(pair.logq)
        kl_qp = categorical_kl(lq, lp).numpy()
        kl_pq = categorical_kl(lp, lq).numpy()
    return {"kl_q_p": float(pair.d @ kl_qp), "kl_p_q": float(pair.d @ kl_pq), "kl_q_p_max": float(kl_qp.max()),
            "ess_raw_frac": float((pi @ rho) ** 2 / (pi @ rho**2)), "ess_clipped_frac": float((pi @ w) ** 2 / (pi @ w**2)),
            "clipped_mass": float(pi[rho > cap].sum()), "truncated_weight_mass": float(pi @ np.clip(rho - cap, 0, None)),
            "support_gap": float(pair.d @ pair.support_gap()), **qs}


# ----------------------------------------------------------------------------
# Constructing behaviors and problems
# ----------------------------------------------------------------------------


def _kl_row(lp: torch.Tensor, d: torch.Tensor, alpha: float) -> float:
    return float(categorical_kl(torch.log_softmax(lp + alpha * d, -1), lp))


def kl_supremum(logits_p: np.ndarray, direction: np.ndarray) -> float:
    """lim_{alpha->inf} KL(softmax(l + alpha d) || softmax(l)) = -log p(argmax d) for one context."""
    p = np.exp(logits_p - logits_p.max())
    p /= p.sum()
    top = direction >= direction.max() - 1e-14
    return float(-math.log(p[top].sum()))


def kl_controlled_logits(logits_p: np.ndarray, direction: np.ndarray, target: float,
                         rel_tol: float = 1e-14) -> tuple[np.ndarray, np.ndarray]:
    """Per context, alpha >= 0 with KL(softmax(l + alpha d) || softmax(l)) = target (bisection; KL is monotone in alpha).

    Raises ValueError when the target is unreachable along the fixed direction.
    """
    lp_all = np.atleast_2d(np.asarray(logits_p, dtype=np.float64))
    d_all = np.atleast_2d(np.asarray(direction, dtype=np.float64))
    out, alphas = lp_all.copy(), np.zeros(lp_all.shape[0])
    if target == 0:
        return out, alphas
    for c in range(lp_all.shape[0]):
        sup = kl_supremum(lp_all[c], d_all[c])
        if not target < sup:
            raise ValueError(f"KL target {target} unreachable along this direction (sup {sup:.6g}) in context {c}")
        lp = torch.log_softmax(torch.as_tensor(lp_all[c]), -1)
        dd = torch.as_tensor(d_all[c])
        lo, hi = 0.0, 1.0
        while _kl_row(lp, dd, hi) < target:
            hi *= 2.0
            if hi > 1e9:
                raise ValueError("KL bisection failed to bracket the target")
        for _ in range(400):
            mid = 0.5 * (lo + hi)
            if _kl_row(lp, dd, mid) < target:
                lo = mid
            else:
                hi = mid
            if hi - lo <= rel_tol * hi:
                break
        alphas[c] = 0.5 * (lo + hi)
        out[c] = lp_all[c] + alphas[c] * d_all[c]
    return out, alphas


def _rng(seed: int, *tags: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), *map(int, tags)]))


def random_bandit(n_contexts: int, n_actions: int, seed: int = 0, sigma_r: float = 0.0,
                  context_spread: float = 1.0) -> Bandit:
    """r[c, a] = shift(c) + N(0, 1): context means differ, so global and context baselines differ."""
    g = _rng(seed, 11, n_contexts, n_actions)
    shift = context_spread * g.standard_normal(n_contexts) if n_contexts > 1 else np.zeros(1)
    return Bandit(shift[:, None] + g.standard_normal((n_contexts, n_actions)), sigma_r=sigma_r)


def random_direction(n_contexts: int, n_actions: int, g: np.random.Generator) -> np.ndarray:
    d = g.standard_normal((n_contexts, n_actions))
    d -= d.mean(-1, keepdims=True)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def make_param(kind: str, n_contexts: int, n_actions: int, seed: int = 0, logit_scale: float = 1.0,
               n_features: int | None = None):
    """(param, theta) for 'tabular' or 'shared_linear' with random logits of scale `logit_scale`."""
    if kind == "tabular":
        g = _rng(seed, 12, n_contexts, n_actions)
        return TabularParam(n_contexts, n_actions), torch.as_tensor(
            logit_scale * g.standard_normal(n_contexts * n_actions))
    if kind == "shared_linear":
        F = n_features or n_actions
        g = _rng(seed, 13, n_contexts, n_actions, F)
        phi = g.standard_normal((n_contexts, n_actions, F)) / math.sqrt(F)
        return SharedLinearParam(phi), torch.as_tensor(logit_scale * g.standard_normal(F))
    raise ValueError(kind)


def random_pair(n_contexts: int, n_actions: int, kl: float, seed: int = 0, param_kind: str = "tabular",
                sigma_r: float = 0.0, logit_scale: float = 1.0, n_features: int | None = None,
                bandit: Bandit | None = None) -> FrozenPair:
    """Random bandit + learner; q = softmax(logits_p + alpha d) with KL(q||p) = kl in every context.

    The fixed random direction is redrawn (deterministically, counted in `pair.direction_draws`) only when the
    target is unreachable along it.
    """
    bandit = bandit or random_bandit(n_contexts, n_actions, seed, sigma_r)
    param, theta = make_param(param_kind, n_contexts, n_actions, seed, logit_scale, n_features)
    with torch.no_grad():
        logits_p = param.logits(theta).numpy()
    g = _rng(seed, 14, n_contexts, n_actions)
    for draw in range(1, 51):
        direction = random_direction(n_contexts, n_actions, g)
        if all(kl < kl_supremum(logits_p[c], direction[c]) for c in range(n_contexts)):
            break
    else:
        raise ValueError(f"KL target {kl} unreachable for 50 random directions")
    logits_q, alpha = kl_controlled_logits(logits_p, direction, kl)
    logq = torch.log_softmax(torch.as_tensor(logits_q), -1).numpy()
    pair = FrozenPair(bandit, param, theta, logq)
    pair.direction, pair.alpha, pair.direction_draws, pair.target_kl = direction, alpha, draw, kl
    return pair


def near_deterministic_logq(logp: np.ndarray, mass: float) -> np.ndarray:
    """Behavior putting `mass` on each context's least-likely learner action, the rest uniform (full support)."""
    logp = np.atleast_2d(logp)
    C, A = logp.shape
    q = np.full((C, A), (1.0 - mass) / (A - 1))
    q[np.arange(C), logp.argmin(-1)] = mass
    return np.log(q)


# ----------------------------------------------------------------------------
# Three-action counterexample and the limited NPG identity (PROPOSAL 3)
# ----------------------------------------------------------------------------


def counterexample_pair() -> FrozenPair:
    bandit = Bandit(np.array([COUNTEREXAMPLE_R]))
    theta = torch.log(torch.tensor(COUNTEREXAMPLE_P, dtype=DT))
    return FrozenPair(bandit, TabularParam(1, 3), theta, np.log(np.array([COUNTEREXAMPLE_Q])))


def three_action_counterexample(step: float = 1e-3) -> dict:
    """g* vs the expected SC update (no baseline) via the production loss; Euclidean and NPG steps on logits."""
    pair = counterexample_pair()
    zero = np.zeros(1)
    g_sc, _ = update_moments(pair, SC, zero)
    g = pair.g_star
    p, q, r = pair.p[0], pair.q[0], pair.bandit.r[0]
    F = pair.fisher()
    npg_dir = np.linalg.pinv(F, rcond=1e-10, hermitian=True) @ g_sc
    var_q = float(q @ r**2 - (q @ r) ** 2)
    return {
        "g_true": g, "g_sc": g_sc,
        "closed_form_error": float(max(np.abs(g - p * (r - p @ r)).max(), np.abs(g_sc - q * (r - q @ r)).max())),
        "loss_gradient_error": float(np.abs(population_loss_gradient(pair, SC, zero) - g_sc).max()),
        "dot": float(g @ g_sc), "cosine": cosine(g, g_sc, TINY),
        "J_before": pair.J, "J_after_sc_step": pair.J_at(pair.theta + step * torch.as_tensor(g_sc)),
        "J_after_npg_sc_step": pair.J_at(pair.theta + step * torch.as_tensor(npg_dir)), "step": step,
        "npg_inner_product": float(g @ npg_dir), "var_q_r": var_q,
        "npg_identity_error": abs(float(g @ npg_dir) - var_q),
    }


def npg_inner_product(pair: FrozenPair, baseline: str = "none") -> dict:
    """g*^T F^+ g_SC vs sum_c d(c) Var_q(r|c); an identity only for full-support tabular softmax one-step bandits."""
    g_sc, _ = update_moments(pair, SC, baseline_values(pair, baseline))
    inner = float(pair.g_star @ np.linalg.pinv(pair.fisher(), rcond=1e-10, hermitian=True) @ g_sc)
    r = pair.bandit.r
    var = float(pair.d @ ((pair.q * r**2).sum(-1) - (pair.q * r).sum(-1) ** 2))
    return {"param": pair.param.name, "n_contexts": pair.bandit.n_contexts, "n_actions": pair.bandit.n_actions,
            "inner": inner, "sum_d_var_q": var, "error": abs(inner - var),
            "sc_dot_gstar": float(pair.g_star @ g_sc)}


# ----------------------------------------------------------------------------
# Optimizer one-step comparison (PROPOSAL 3, 6.2, 10.1)
# ----------------------------------------------------------------------------


@dataclass
class StepConfig:
    norm_step: float = 1e-2       # fixed parameter-norm step
    sgd_lr: float = 0.1
    adam_lr: float = 1e-2
    adam_betas: tuple = (0.9, 0.999)
    adam_eps: float = 1e-8
    npg_lr: float = 1e-2
    kl_target: float = 1e-3       # matched E_c KL(p_old || p_new)
    warmup_steps: int = 20        # shared frozen Adam state: common minibatch-PG warm-up
    warmup_batch: int = 32
    pinv_rcond: float = 1e-10


def kl_after_step(pair: FrozenPair, delta: np.ndarray) -> float:
    """E_c d(c) KL(p_old || p_new) for theta_new = theta + delta."""
    with torch.no_grad():
        new = log_policy(pair.param, pair.theta + torch.as_tensor(delta, dtype=DT))
        return float(torch.as_tensor(pair.d) @ categorical_kl(torch.as_tensor(pair.logp), new))


def matched_kl_scale(pair: FrozenPair, direction: np.ndarray, target: float, rel_tol: float = 1e-13) -> float:
    """Parameter-norm s with KL(p_old || p(theta + s u)) = target, u = direction/|direction| (NaN if unreachable).

    Logits are linear in theta for both parametrizations, so the KL is convex along the ray and increasing in s.
    """
    n = float(np.linalg.norm(direction))
    if n < TINY:
        return float("nan")
    u = direction / n
    lo, hi = 0.0, 1e-3
    while kl_after_step(pair, hi * u) < target:
        hi *= 2.0
        if hi > 1e6:
            return float("nan")
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if kl_after_step(pair, mid * u) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= rel_tol * hi:
            break
    return 0.5 * (lo + hi)


def _adam_step(theta: torch.Tensor, ascent: np.ndarray, cfg: StepConfig, state: dict | None = None) -> np.ndarray:
    p = torch.nn.Parameter(theta.detach().clone())
    opt = torch.optim.Adam([p], lr=cfg.adam_lr, betas=tuple(cfg.adam_betas), eps=cfg.adam_eps)
    if state is not None:
        opt.load_state_dict(copy.deepcopy(state))
    p.grad = torch.as_tensor(-np.asarray(ascent), dtype=DT)  # minimize -J
    opt.step()
    return (p.detach() - theta).numpy()


def sample_updates(pair: FrozenPair, est: Estimator, b: np.ndarray, offset: float, n: int,
                   g: np.random.Generator) -> np.ndarray:
    """n iid per-sample updates (c ~ d, a ~ q, y = r + offset + noise) from the production gradients. [n, P]"""
    c = g.choice(pair.bandit.n_contexts, size=n, p=pair.d)
    cdf = np.cumsum(pair.q[c], axis=1)
    a = np.minimum((cdf < g.random(n)[:, None] * cdf[:, -1:]).sum(1), pair.bandit.n_actions - 1)
    A = advantage(pair, b, offset)[c, a] + pair.bandit.sigma_r * g.standard_normal(n)
    U = A[:, None] * pair.S(est)[c, a]
    if est.acer:
        U = U + pair.acer_correction(est.cap, advantage(pair, b, offset))[c]
    return U


def adam_warmup_state(pair: FrozenPair, b: np.ndarray, offset: float, cfg: StepConfig, seed: int = 0) -> dict:
    """Adam state after `warmup_steps` minibatch-PG steps on the same frozen (p, q, baseline); shared by all estimators."""
    g = _rng(seed, 21)
    p = torch.nn.Parameter(pair.theta.clone())
    opt = torch.optim.Adam([p], lr=cfg.adam_lr, betas=tuple(cfg.adam_betas), eps=cfg.adam_eps)
    for _ in range(cfg.warmup_steps):
        p.grad = torch.as_tensor(-sample_updates(pair, PG, b, offset, cfg.warmup_batch, g).mean(0))
        opt.step()
    return copy.deepcopy(opt.state_dict())


def optimizer_steps(pair: FrozenPair, ghat: np.ndarray, cfg: StepConfig, frozen_state: dict) -> dict[str, np.ndarray]:
    """Parameter step of each optimizer for the same expected update ghat (ascent)."""
    gn = float(np.linalg.norm(ghat))
    F_pinv = np.linalg.pinv(pair.fisher(), rcond=cfg.pinv_rcond, hermitian=True)
    return {
        "raw": cfg.norm_step * ghat / gn if gn >= TINY else np.full_like(ghat, np.nan),
        "sgd": cfg.sgd_lr * ghat,
        "adam_zero_state": _adam_step(pair.theta, ghat, cfg),
        "adam_frozen_state": _adam_step(pair.theta, ghat, cfg, frozen_state),
        "npg": cfg.npg_lr * F_pinv @ ghat,
    }


def one_step_comparison(pair: FrozenPair, estimators, baseline: str = "none", offset: float = 0.0,
                        cfg: StepConfig | None = None, seed: int = 0, optimizers=OPTIMIZERS) -> list[dict]:
    """Raw gradient, optimizer step and normalized / matched-KL step, each with the exact J change."""
    cfg = cfg or StepConfig()
    b = baseline_values(pair, baseline, offset)
    state = adam_warmup_state(pair, b, offset, cfg, seed)
    state_before = copy.deepcopy(state)
    g = pair.g_star
    out = []
    for est in estimators:
        ghat, _ = update_moments(pair, est, b, offset)
        steps = optimizer_steps(pair, ghat, cfg, state)
        for opt in optimizers:
            delta = steps[opt]
            dn = float(np.linalg.norm(delta))
            ok = np.isfinite(dn) and dn >= TINY
            u = delta / dn if ok else delta
            s_kl = matched_kl_scale(pair, delta, cfg.kl_target) if ok else float("nan")
            rec = {"estimator": est.label, "family": est.name, "optimizer": opt, "baseline": baseline,
                   "offset": offset,
                   "raw_grad_norm": float(np.linalg.norm(ghat)), "raw_grad_dot": float(g @ ghat),
                   "raw_grad_cos": cosine(ghat, g, TINY),
                   "step_norm": dn, "step_cos": cosine(delta, g, TINY) if ok else float("nan"),
                   "step_first_order_dJ": float(g @ delta) if ok else float("nan"),
                   "step_dJ": pair.J_at(pair.theta + torch.as_tensor(delta)) - pair.J if ok else float("nan"),
                   "step_kl": kl_after_step(pair, delta) if ok else float("nan"),
                   "norm_step": cfg.norm_step,
                   "norm_step_dJ": pair.J_at(pair.theta + torch.as_tensor(cfg.norm_step * u)) - pair.J
                   if ok else float("nan"),
                   "kl_target": cfg.kl_target, "kl_step_scale": s_kl,
                   "kl_step_dJ": pair.J_at(pair.theta + torch.as_tensor(s_kl * u)) - pair.J
                   if np.isfinite(s_kl) else float("nan")}
            out.append(rec)
    # the shared frozen state must not have been mutated by any estimator's step
    same = all(torch.equal(state["state"][0][k], state_before["state"][0][k]) for k in ("exp_avg", "exp_avg_sq"))
    for rec in out:
        rec["frozen_state_unchanged"] = bool(same)
    return out


# ----------------------------------------------------------------------------
# Same-context group baselines (PROPOSAL 2.3, 6.2, 11)
# ----------------------------------------------------------------------------


def compositions(n: int, k: int) -> np.ndarray:
    """All count vectors of n draws over k categories (stars and bars). [M, k]"""
    bars = np.array(list(itertools.combinations(range(n + k - 1), k - 1)), dtype=np.int64).reshape(-1, k - 1)
    ext = np.concatenate([np.full((len(bars), 1), -1), bars, np.full((len(bars), 1), n + k - 1)], 1)
    return np.diff(ext, axis=1) - 1


def n_compositions(n: int, k: int) -> int:
    return math.comb(n + k - 1, k - 1)


def _check_group(n: int, kind: str) -> None:
    if kind not in GROUP_KINDS:
        raise ValueError(kind)
    if n < 1:
        raise ValueError("group size must be >= 1")
    if n == 1 and kind in ("loo", "corrected"):
        raise ValueError(f"{kind} group baseline is undefined for group size n = 1 (no other sample)")


def group_target(r: np.ndarray, q: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Cov_q(r, u) = E_q[(r - V^q) S]: the expected update with the exact context baseline V^q."""
    return np.einsum("a,a,ap->p", q, r - q @ r, S)


def group_gradient_exact(r: np.ndarray, q: np.ndarray, S: np.ndarray, n: int, kind: str, sigma_r: float = 0.0,
                         max_compositions: int = 50_000) -> dict:
    """Exact mean/cov of the group update (1/n) sum_i (y_i - b_i) S[a_i] for one context, by multinomial enumeration.

    kind: mean (b_i = group mean incl. own sample), loo (mean of the others), corrected (n/(n-1) x mean).
    Reward noise enters exactly: the update is linear in y with coefficient (scale/n)(S[a_i] - mean_j S[a_j]).
    """
    _check_group(n, kind)
    on = q > 0
    r_s, q_s, S_s = np.asarray(r, float)[on], q[on], S[on]
    k = int(on.sum())
    M = n_compositions(n, k)
    if M > max_compositions:
        raise ValueError(f"{M} compositions exceed max_compositions={max_compositions}; use group_gradient_mc")
    K = compositions(n, k).astype(np.float64)
    w = np.exp(gammaln(n + 1) - gammaln(K + 1).sum(1) + K @ np.log(q_s))
    ybar = K @ r_s / n
    ubar = K @ S_s / n
    if kind == "loo":
        b_own = (n * ybar[:, None] - r_s[None, :]) / (n - 1)            # [M, k] baseline of a sample at action a
        g = np.einsum("ma,ma,ap->mp", K, r_s[None, :] - b_own, S_s) / n
        scale = n / (n - 1)
    else:
        g = (K * r_s) @ S_s / n - ybar[:, None] * ubar
        scale = n / (n - 1) if kind == "corrected" else 1.0
        g = scale * g
    mean = w @ g
    second = np.einsum("m,mp,mq->pq", w, g, g)
    if sigma_r > 0:
        D = S_s[None, :, :] - ubar[:, None, :]
        second = second + (scale * sigma_r / n) ** 2 * np.einsum("m,ma,map,maq->pq", w, K, D, D)
    return {"mean": mean, "cov": second - np.outer(mean, mean), "exact": True, "n_compositions": M,
            "prob_mass": float(w.sum())}


def group_updates_sampled(r: np.ndarray, q: np.ndarray, S: np.ndarray, n: int, kind: str, sigma_r: float,
                          n_groups: int, g: np.random.Generator, center: np.ndarray | None = None,
                          external_b: float | None = None) -> np.ndarray:
    """Sampled group updates [G, P]; optional common `center` subtracted from every score, or an external baseline."""
    if external_b is None:
        _check_group(n, kind)
    a = g.choice(len(q), size=(n_groups, n), p=q)
    y = np.asarray(r, float)[a] + sigma_r * g.standard_normal((n_groups, n))
    U = S[a] if center is None else S[a] - center
    scale = 1.0
    if external_b is not None:
        b = np.full_like(y, external_b)
    elif kind == "loo":
        b = (y.sum(1, keepdims=True) - y) / (n - 1)
    else:
        b = y.mean(1, keepdims=True)
        scale = n / (n - 1) if kind == "corrected" else 1.0
    return scale * np.einsum("gi,gip->gp", y - b, U) / n


def group_gradient_mc(r, q, S, n, kind, sigma_r=0.0, n_groups=20_000, seed=0) -> dict:
    U = group_updates_sampled(r, q, S, n, kind, sigma_r, n_groups, _rng(seed, 31, n))
    return {"mean": U.mean(0), "se": U.std(0, ddof=1) / math.sqrt(n_groups), "cov": np.cov(U.T, ddof=1).reshape(
        U.shape[1], U.shape[1]), "exact": False, "n_groups": n_groups}


def group_center_redundancy(r, q, S, center, n, sigma_r=0.0, n_groups=256, seed=0) -> dict:
    """Max |g(S) - g(S - center)| per group: exactly 0 with a same-group mean / LOO baseline, not with an external one."""
    out = {}
    for kind in ("mean", "loo"):
        if n == 1 and kind == "loo":
            continue
        g1 = group_updates_sampled(r, q, S, n, kind, sigma_r, n_groups, _rng(seed, 32, n))
        g2 = group_updates_sampled(r, q, S, n, kind, sigma_r, n_groups, _rng(seed, 32, n), center=center)
        out[kind] = float(np.abs(g1 - g2).max())
    vq = float(q @ r)
    g1 = group_updates_sampled(r, q, S, n, "mean", sigma_r, n_groups, _rng(seed, 32, n), external_b=vq)
    g2 = group_updates_sampled(r, q, S, n, "mean", sigma_r, n_groups, _rng(seed, 32, n), center=center, external_b=vq)
    out["external_vq"] = float(np.abs(g1 - g2).max())
    return out


def global_vs_context_centering(pair: FrozenPair, batch_size: int) -> dict:
    """Global (cross-context) centering leaves the per-context residual V^q(c) - mu and its drift; SC removes it.

    resid_batch is E[y_i - ybar_batch | c_i = c] = ((n-1)/n)(V^q(c) - mu) for a batch mean that includes sample i.
    """
    vq = pair.vq()
    mu = float(pair.d @ vq)
    resid = vq - mu
    m1 = pair.m_w(PG)
    drift = np.einsum("c,c,cp->p", pair.d, resid, m1)
    pg_global, _ = update_moments(pair, PG, np.full_like(vq, mu))
    pg_ctx, _ = update_moments(pair, PG, vq)
    sc_global, _ = update_moments(pair, SC, np.full_like(vq, mu))
    return {"batch_size": batch_size, "resid_population": resid,
            "resid_batch": (batch_size - 1) / batch_size * resid, "global_mean": mu,
            "resid_weighted_mean": float(pair.d @ resid), "drift_norm": float(np.linalg.norm(drift)),
            "pg_global_minus_pg_context_norm": float(np.linalg.norm(pg_global - pg_ctx)),
            "pg_global_minus_drift_minus_pg_context_err": float(np.abs(pg_global - drift - pg_ctx).max()),
            "sc_global_minus_pg_context_err": float(np.abs(sc_global - pg_ctx).max()),
            "g_star_norm": float(np.linalg.norm(pair.g_star))}


# ----------------------------------------------------------------------------
# Suite
# ----------------------------------------------------------------------------


def _floats(xs) -> list[float]:
    from .config import inf_float

    return [inf_float(x) for x in xs]


def _mid(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


def bandit_suite(out_dir: Path, cfg: dict) -> dict:
    """Exact bandit sweeps (KL x caps x baselines x offsets x group sizes) -> results dict + four figures.

    cfg follows experiment_plan.yaml `oracles.bandit`; optional keys: seed, sigma_r, batch_size, baseline_errors,
    reward_noise, mechanism_kl, step (StepConfig fields), group_mc_groups, max_compositions, optimizers.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    seed = int(cfg.get("seed", 0))
    A_list = [int(a) for a in cfg["n_actions"]]
    C_list = [int(c) for c in cfg["n_contexts"]]
    kls = _floats(cfg["kls"])
    caps = _floats(cfg["caps"])
    offsets = _floats(cfg["offsets"])
    groups = [int(n) for n in cfg["group_sizes"]]
    sigma_r = float(cfg.get("sigma_r", 0.5))
    n_batch = int(cfg.get("batch_size", 64))
    errs = _floats(cfg.get("baseline_errors", [0.0, 0.1, 0.3, 1.0, 3.0]))
    noises = _floats(cfg.get("reward_noise", [0.0, 0.5, 2.0]))
    step_cfg = StepConfig(**cfg.get("step", {}))
    optimizers = tuple(cfg.get("optimizers") or OPTIMIZERS)
    unknown = set(optimizers) - set(OPTIMIZERS)
    if unknown:
        raise ValueError(f"unknown optimizers {sorted(unknown)}")
    A_mid, C_max = _mid(A_list), max(C_list)
    kl_mech = float(cfg.get("mechanism_kl", _mid([k for k in kls if k > 0] or [0.1])))
    cap_main = 2.0 if 2.0 in caps else caps[0]
    ests = standard_estimators(caps)
    core = [PG, SC, tis(cap_main), tis(cap_main, True), IS, IS_SC]
    timing, checks, findings = {}, {}, []

    def pair_meta(pair, C, A, kind, kl):
        return {"n_contexts": C, "n_actions": A, "param": kind, "kl_target": kl, "sigma_r": pair.bandit.sigma_r,
                "n_params": pair.n_params, "direction_draws": int(getattr(pair, "direction_draws", 0)),
                **ratio_diagnostics(pair, cap_main)}

    # A. frontier: KL x caps x baselines (offset 0)
    t0 = time.time()
    frontier, pairs_meta = [], []
    for C in C_list:
        for kind in (["tabular"] if C == 1 else ["tabular", "shared_linear"]):
            for A in A_list:
                for kl in kls:
                    pair = random_pair(C, A, kl, seed, kind, sigma_r)
                    meta = pair_meta(pair, C, A, kind, kl)
                    pairs_meta.append(meta)
                    for est in ests:
                        for bl in ("none", "global", "vq", "vp"):
                            frontier.append({**analyze(pair, est, bl, batch_size=n_batch),
                                             **{k: meta[k] for k in ("n_contexts", "n_actions", "param", "kl_target")},
                                             "kl_q_p": meta["kl_q_p"]})
    timing["frontier"] = time.time() - t0

    # B. offsets: expected SC invariant, variance not
    t0 = time.time()
    offset_recs = []
    for C in C_list:
        for kl in kls:
            pair = random_pair(C, A_mid, kl, seed, "tabular", sigma_r)
            for off in offsets:
                for bl in ("none", "global", "vq"):
                    for est in core:
                        offset_recs.append({**analyze(pair, est, bl, offset=off, batch_size=n_batch),
                                            "n_contexts": C, "n_actions": A_mid, "kl_target": kl})
    timing["offsets"] = time.time() - t0

    # C. critic error x mismatch
    t0 = time.time()
    crit = []
    for kind in ("tabular", "shared_linear"):
        for kl in kls:
            pair = random_pair(C_max, A_mid, kl, seed, kind, sigma_r)
            for eps in errs:
                for est in (PG, SC, tis(cap_main), tis(cap_main, True)):
                    crit.append({**analyze(pair, est, "vq_err", eps=eps, batch_size=n_batch),
                                 "n_contexts": C_max, "n_actions": A_mid, "param": kind, "kl_target": kl})
    timing["critic_error"] = time.time() - t0

    # D. reward noise
    noise_recs = []
    for s in noises:
        pair = random_pair(C_max, A_mid, kl_mech, seed, "tabular", s)
        for bl in ("none", "vq"):
            for est in core:
                noise_recs.append({**analyze(pair, est, bl, batch_size=n_batch), "sigma_r": s, "kl_target": kl_mech})

    # E. special cases: counterexample, near-deterministic behavior, constant reward
    t0 = time.time()
    ce = three_action_counterexample()
    special = {"counterexample": ce}
    ref_path = Path(__file__).resolve().parents[2] / "reference" / "oracle_checks_result.json"
    if ref_path.exists():
        ref = json.loads(ref_path.read_text())["three_action_counterexample"]
        special["counterexample_vs_reference_numpy"] = {
            k: abs(ce[k2] - ref[k]) for k, k2 in (("dot", "dot"), ("cosine", "cosine"), ("J_before", "J_before"),
                                                   ("J_after_sc_step_0.001", "J_after_sc_step"),
                                                   ("npg_inner_product", "npg_inner_product"), ("var_q_r", "var_q_r"))}
        checks["counterexample_matches_reference_numpy"] = max(
            special["counterexample_vs_reference_numpy"].values()) < 1e-12
    checks["counterexample_sc_is_descent"] = ce["dot"] < 0 and ce["J_after_sc_step"] < ce["J_before"]
    checks["counterexample_npg_restores_ascent"] = ce["J_after_npg_sc_step"] > ce["J_before"]
    checks["counterexample_npg_identity"] = ce["npg_identity_error"] < 1e-10

    near = []
    for C in C_list:
        base = random_pair(C, A_mid, 0.0, seed, "tabular", sigma_r)
        for mass in (1 - 1e-2, 1 - 1e-4, 1 - 1e-6):
            pair = FrozenPair(base.bandit, base.param, base.theta, near_deterministic_logq(base.logp, mass))
            meta = ratio_diagnostics(pair, cap_main)
            for est in core + [acer(cap_main)]:
                near.append({**analyze(pair, est, "vq", batch_size=n_batch), "n_contexts": C, "q_mass": mass,
                             "kl_q_p": meta["kl_q_p"], "ess_raw_frac": meta["ess_raw_frac"],
                             "ess_clipped_frac": meta["ess_clipped_frac"]})
    special["near_deterministic"] = near

    const = []
    for C in C_list:
        for kl in kls:
            pair = random_pair(C, A_mid, kl, seed, "tabular", 0.0,
                               bandit=Bandit(np.full((C, A_mid), 1.0)))
            for est in core:
                rec = analyze(pair, est, "none", batch_size=n_batch)
                U = per_sample_updates(pair, est, np.zeros(C))
                rec.update(n_contexts=C, kl_target=kl,
                           max_single_sample_norm=float(np.linalg.norm(U, axis=-1).max()))
                const.append(rec)
    special["constant_reward"] = const
    sc_const = [r for r in const if r["sc"]]
    checks["constant_reward_expected_sc_zero"] = max(r["mean_norm"] for r in sc_const) < 1e-12
    special["constant_reward_single_sample_sc_nonzero"] = max(
        r["max_single_sample_norm"] for r in sc_const if r["kl_target"] > 0)
    timing["special"] = time.time() - t0

    # F. exact identities on the frontier pairs
    t0 = time.time()
    ident = {"p_eq_q_max_diff": 0.0, "is_sc_minus_is": 0.0, "is_minus_gstar": 0.0, "acer_minus_is": 0.0,
             "cond_decomposition": 0.0, "centered_minus_cov": 0.0, "loss_gradient": 0.0, "offset_sc_invariance": 0.0}
    for C in C_list:
        for kind in (["tabular"] if C == 1 else ["tabular", "shared_linear"]):
            for A in A_list:
                p0 = random_pair(C, A, 0.0, seed, kind, sigma_r)
                b = baseline_values(p0, "vq")
                U0 = per_sample_updates(p0, PG, b)
                for est in (SC, tis(cap_main), tis(cap_main, True)):
                    ident["p_eq_q_max_diff"] = max(ident["p_eq_q_max_diff"],
                                                   float(np.abs(per_sample_updates(p0, est, b) - U0).max()))
                pair = random_pair(C, A, kl_mech, seed, kind, sigma_r)
                for bl in BASELINES:
                    b = baseline_values(pair, bl, eps=0.5)
                    ident["is_sc_minus_is"] = max(ident["is_sc_minus_is"], float(np.abs(
                        per_sample_updates(pair, IS_SC, b) - per_sample_updates(pair, IS, b)).max()))
                    m_is = update_moments(pair, IS, b)[0]
                    ident["is_minus_gstar"] = max(ident["is_minus_gstar"], float(np.abs(m_is - pair.g_star).max()))
                    for c in caps:
                        ident["acer_minus_is"] = max(ident["acer_minus_is"], float(np.abs(
                            update_moments(pair, acer(c), b)[0] - m_is).max()))
                    for est in (PG, tis(cap_main), IS):
                        dec = conditional_baseline_decomposition(pair, est.weight, est.cap, b)
                        ident["cond_decomposition"] = max(ident["cond_decomposition"], dec["decomposition_error"])
                        ident["centered_minus_cov"] = max(ident["centered_minus_cov"], dec["centered_minus_cov_error"])
                    for est in core:
                        ident["loss_gradient"] = max(ident["loss_gradient"], float(np.abs(
                            population_loss_gradient(pair, est, b) - update_moments(pair, est, b)[0]).max()))
                m0 = update_moments(pair, SC, np.zeros(C))[0]
                for off in offsets:
                    ident["offset_sc_invariance"] = max(ident["offset_sc_invariance"], float(np.abs(
                        update_moments(pair, SC, np.zeros(C), off)[0] - m0).max()))
    for k, v in ident.items():
        checks[f"identity_{k}"] = v < 1e-10
    timing["identities"] = time.time() - t0

    # G. limited NPG identity
    npg = [npg_inner_product(counterexample_pair())]
    for C in C_list:
        for kind in (["tabular"] if C == 1 else ["tabular", "shared_linear"]):
            npg.append(npg_inner_product(random_pair(C, A_mid, kl_mech, seed, kind, sigma_r)))
    checks["npg_identity_tabular"] = all(r["error"] < 1e-10 for r in npg if r["param"] == "tabular")
    shared = [r for r in npg if r["param"] == "shared_linear"]
    if shared:
        findings.append(f"NPG identity g*^T F^+ g_SC = E_d Var_q(r) holds for tabular softmax (max error "
                        f"{max(r['error'] for r in npg if r['param'] == 'tabular'):.1e}); with shared linear features "
                        f"the error is {max(r['error'] for r in shared):.3g}: it does not generalize.")

    # H. optimizer one-step comparison on frozen pairs
    t0 = time.time()
    opt_recs = []
    for rec in one_step_comparison(counterexample_pair(), [PG, SC, tis(cap_main), tis(cap_main, True), IS], "none",
                                   cfg=step_cfg, seed=seed, optimizers=optimizers):
        opt_recs.append({**rec, "case": "counterexample"})
    for kind in ("tabular", "shared_linear"):
        pair = random_pair(C_max, A_mid, kl_mech, seed, kind, sigma_r)
        for bl in ("none", "vq"):
            for rec in one_step_comparison(pair, [PG, SC, tis(cap_main), tis(cap_main, True), IS], bl, cfg=step_cfg,
                                           seed=seed, optimizers=optimizers):
                opt_recs.append({**rec, "case": f"C{C_max}_A{A_mid}_{kind}_kl{kl_mech:g}"})
    checks["optimizer_frozen_state_shared"] = all(r["frozen_state_unchanged"] for r in opt_recs)
    timing["optimizer"] = time.time() - t0

    # I. same-context group baselines (exact enumeration where feasible, else MC with SE)
    t0 = time.time()
    group_recs = []
    max_comp = int(cfg.get("max_compositions", 50_000))
    n_mc = int(cfg.get("group_mc_groups", 20_000))
    for A in sorted({min(A_list), A_mid}):
        pair = random_pair(1, A, kl_mech, seed, "tabular", sigma_r)
        r, q = pair.bandit.r[0], pair.q[0]
        for est in (PG, tis(cap_main)):
            S = pair.S(est)[0]
            target = group_target(r, q, S)
            tn2 = float(target @ target)
            _, cov1 = update_moments(pair, est, pair.vq())
            for n in groups:
                for kind in GROUP_KINDS:
                    rec = {"n_actions": A, "estimator": est.label, "group_size": n, "kind": kind,
                           "target_norm": math.sqrt(tn2), "vq_baseline_batch_var": float(np.trace(cov1)) / n}
                    try:
                        _check_group(n, kind)
                    except ValueError as e:
                        group_recs.append({**rec, "status": "undefined", "reason": str(e)})
                        continue
                    if n_compositions(n, int((q > 0).sum())) <= max_comp:
                        res = group_gradient_exact(r, q, S, n, kind, pair.bandit.sigma_r, max_comp)
                        se = np.zeros_like(target)
                    else:
                        res = group_gradient_mc(r, q, S, n, kind, pair.bandit.sigma_r, n_mc, seed)
                        se = res["se"]
                    mean = res["mean"]
                    rec.update(status="exact" if res["exact"] else "mc",
                               projection_ratio=float(mean @ target / tn2),
                               projection_ratio_se=float(np.linalg.norm(se * target) / tn2),
                               bias_vs_target_norm=float(np.linalg.norm(mean - target)),
                               shrink_formula=(n - 1) / n, batch_var=float(np.trace(res["cov"])),
                               batch_mse_vs_target=float(np.linalg.norm(mean - target) ** 2 + np.trace(res["cov"])))
                    group_recs.append(rec)
            m1 = pair.m_w(PG)[0]
            for n in groups:
                red = group_center_redundancy(r, q, S, m1, n, pair.bandit.sigma_r, 256, seed)
                group_recs.append({"n_actions": A, "estimator": est.label, "group_size": n, "kind": "redundancy",
                                   **{f"center_diff_{k}": v for k, v in red.items()}})
    exact_mean = [g for g in group_recs if g.get("status") == "exact" and g["kind"] == "mean"]
    exact_loo = [g for g in group_recs if g.get("status") == "exact" and g["kind"] in ("loo", "corrected")]
    checks["group_mean_shrinkage_exact"] = all(abs(g["projection_ratio"] - g["shrink_formula"]) < 1e-10
                                               and abs(g["bias_vs_target_norm"] - (1 - g["shrink_formula"]) *
                                                       g["target_norm"]) < 1e-10 for g in exact_mean)
    checks["group_loo_unbiased_exact"] = all(g["bias_vs_target_norm"] < 1e-10 for g in exact_loo)
    mc = [g for g in group_recs if g.get("status") == "mc" and g["kind"] != "mean"]
    checks["group_loo_unbiased_mc_5se"] = all(abs(g["projection_ratio"] - 1.0) < 5 * g["projection_ratio_se"] + 1e-12
                                              for g in mc)
    red = [g for g in group_recs if g["kind"] == "redundancy"]
    checks["group_mean_center_redundancy"] = all(g["center_diff_mean"] < 1e-12 for g in red)
    gvc = global_vs_context_centering(random_pair(C_max, A_mid, kl_mech, seed, "tabular", sigma_r), n_batch)
    checks["global_centering_leaves_context_residual"] = (max(abs(gvc["resid_population"])) > 1e-3
                                                         and gvc["sc_global_minus_pg_context_err"] < 1e-10)
    timing["groups"] = time.time() - t0

    # ACER vs SC summary at the mechanism point
    acer_vs_sc = [r for r in frontier if r["n_contexts"] == C_max and r["n_actions"] == A_mid
                  and r["param"] == "tabular" and r["kl_target"] == kl_mech and r["family"] in
                  ("tis", "tis_sc", "acer", "is", "pg", "sc")]

    t0 = time.time()
    figures = {
        "bias_variance_frontier": _fig_frontier(frontier, out_dir / "bias_variance_frontier.png", C_max, A_mid,
                                                kl_mech, cap_main),
        "critic_error_x_mismatch": _fig_critic(crit, out_dir / "critic_error_x_mismatch.png", cap_main),
        "optimizer_one_step": _fig_optimizer(opt_recs, out_dir / "optimizer_one_step.png", optimizers),
        "group_baselines": _fig_groups(group_recs, gvc, out_dir / "group_baselines.png"),
    }
    timing["figures"] = time.time() - t0
    timing["total"] = time.time() - t_start

    findings += _bandit_findings(frontier, crit, opt_recs, ce, kl_mech, cap_main, C_max, A_mid)
    results = to_jsonable({
        "note": "Exact float64 oracle computations on synthetic bandits; mechanism evidence, not RL training results.",
        "config": {**{k: v for k, v in cfg.items() if k != "step"}, "seed": seed, "sigma_r": sigma_r,
                   "batch_size": n_batch, "baseline_errors": errs, "reward_noise": noises, "mechanism_kl": kl_mech,
                   "cap_main": cap_main, "step": asdict(step_cfg), "optimizers": list(optimizers)},
        "checks": checks, "findings": findings, "identity_max_errors": ident, "timing_seconds": timing,
        "figures": figures, "pairs": pairs_meta, "frontier": frontier, "offsets": offset_recs,
        "critic_error": crit, "reward_noise": noise_recs, "special": special, "npg_identity": npg,
        "optimizer_one_step": opt_recs, "group_baselines": group_recs, "global_vs_context": gvc,
        "acer_vs_sc": acer_vs_sc,
    })
    write_json(out_dir / "results.json", results)
    return results


def _bandit_findings(frontier, crit, opt_recs, ce, kl, cap, C, A) -> list[str]:
    """Short computed statements (numbers come from the records, nothing is preset)."""
    out = [f"Three-action counterexample: dot(g*, g_SC) = {ce['dot']:.8f}, cos = {ce['cosine']:.8f}; a "
           f"{ce['step']:g} Euclidean step along g_SC moves J {ce['J_before']:.8f} -> {ce['J_after_sc_step']:.8f}; "
           f"g*^T F^+ g_SC = {ce['npg_inner_product']:.10f} vs Var_q(r) = {ce['var_q_r']:.10f}."]

    def pick(fam, bl):
        rs = [r for r in frontier if r["family"] == fam and r["baseline"] == bl and r["n_contexts"] == C
              and r["n_actions"] == A and r["param"] == "tabular" and r["kl_target"] == kl
              and (r["cap"] in (None, cap))]
        return rs[0] if rs else None

    for bl in ("none", "vq"):
        a, b_ = pick("tis", bl), pick("tis_sc", bl)
        if a and b_:
            out.append(f"C={C}, A={A}, KL={kl:g}, baseline={bl}: TIS bias {a['bias_norm']:.4g} / MSE {a['mse']:.4g} vs "
                       f"TIS SC bias {b_['bias_norm']:.4g} / MSE {b_['mse']:.4g} (batch {a['batch_size']}).")
    worse = [r for r in crit if r["family"] == "sc" and r["eps"] == 0.0 and r["kl_target"] > 0]
    for r in worse:
        pg = next(x for x in crit if x["family"] == "pg" and x["eps"] == 0.0 and x["kl_target"] == r["kl_target"]
                  and x["param"] == r["param"])
        if r["mse"] > pg["mse"] * (1 + 1e-9):
            out.append(f"With the exact baseline V^q ({r['param']}, KL={r['kl_target']:g}) SC has higher MSE than PG "
                       f"({r['mse']:.4g} vs {pg['mse']:.4g}); with an exact baseline centering changes only the variance.")
            break
    neg = [r for r in opt_recs if r["case"] == "counterexample" and r["family"] == "sc" and r["kl_step_dJ"] < 0]
    if neg:
        out.append("Counterexample, matched-KL step: SC decreases J under " +
                   ", ".join(sorted({r["optimizer"] for r in neg})) + ".")
    return out


# ----------------------------------------------------------------------------
# Figures (built only from the computed records)
# ----------------------------------------------------------------------------

_EXTRA_COLORS = {"is_sc": "#6250d6", "acer": "#e34948"}
_MARKERS = {"pg": "o", "sc": "s", "tis": "^", "tis_sc": "v", "is": "D", "is_sc": "x", "acer": "P"}
_OPT_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")


def _plt():
    from . import plotting

    plotting.apply_style()
    import matplotlib.pyplot as plt

    return plt, plotting


def _fam_color(plotting, fam: str) -> str:
    return _EXTRA_COLORS.get(fam) or plotting.color(fam)


def _fam_label(plotting, fam: str) -> str:
    return {"is_sc": "IS SC", "acer": "ACER trunc.-corr."}.get(fam) or plotting.label(fam)


def _fig_frontier(frontier, path: Path, C: int, A: int, kl_fixed: float, cap_main: float) -> str:
    plt, plotting = _plt()
    sel = [r for r in frontier if r["n_contexts"] == C and r["n_actions"] == A and r["param"] == "tabular"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), constrained_layout=True)
    for j, bl in enumerate(("none", "vq")):
        ax = axes[0, j]
        for fam in ("pg", "sc", "tis", "tis_sc", "is", "acer"):
            rs = sorted([r for r in sel if r["baseline"] == bl and r["family"] == fam and r["cap"] in (None, cap_main)],
                        key=lambda r: r["kl_target"])
            if not rs:
                continue
            ax.plot([r["var_batch"] for r in rs], [r["bias_norm"] for r in rs], marker=_MARKERS[fam], ms=5, lw=1.5,
                    color=_fam_color(plotting, fam), label=_fam_label(plotting, fam))
            ax.annotate(f"KL {rs[-1]['kl_target']:g}", (rs[-1]["var_batch"], rs[-1]["bias_norm"]), fontsize=7,
                        color=plotting.TEXT2, xytext=(4, 2), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_title(f"KL sweep (TIS cap {cap_main:g}), baseline = {bl}")
        ax.set_xlabel(f"batch variance tr Cov / n")
        ax.set_ylabel("population bias norm |E g_hat - g*|")
        ax = axes[1, j]
        for fam in ("tis", "tis_sc", "acer"):
            rs = [r for r in sel if r["baseline"] == bl and r["family"] == fam and r["kl_target"] == kl_fixed]
            rs = sorted(rs, key=lambda r: r["cap"])
            if not rs:
                continue
            ax.plot([r["var_batch"] for r in rs], [r["bias_norm"] for r in rs], marker=_MARKERS[fam], ms=5, lw=1.5,
                    color=_fam_color(plotting, fam), label=_fam_label(plotting, fam))
            for r in rs:
                ax.annotate(f"c={r['cap']:g}", (r["var_batch"], r["bias_norm"]), fontsize=7, color=plotting.TEXT2,
                            xytext=(4, 2), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_title(f"cap sweep at KL = {kl_fixed:g}, baseline = {bl}")
        ax.set_xlabel("batch variance tr Cov / n")
        ax.set_ylabel("population bias norm")
    axes[0, 0].legend(loc="best")
    axes[1, 0].legend(loc="best")
    fig.suptitle(f"Exact bias vs variance, categorical bandit C={C}, A={A} (tabular, float64 enumeration)",
                 color=plotting.TEXT)
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def _diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("sc_div", ["#2a78d6", "#f0efec", "#e34948"])


def _fig_critic(crit, path: Path, cap: float) -> str:
    plt, plotting = _plt()
    kinds = sorted({r["param"] for r in crit})
    pairs = (("pg", "sc", "SC vs PG"), ("tis", "tis_sc", f"TIS SC vs TIS (c={cap:g})"))
    fig, axes = plt.subplots(len(kinds), 2, figsize=(10, 3.8 * len(kinds)), constrained_layout=True, squeeze=False)
    for i, kind in enumerate(kinds):
        rs = [r for r in crit if r["param"] == kind]
        kls = sorted({r["kl_target"] for r in rs})
        eps = sorted({r["eps"] for r in rs})
        for j, (base, cen, title) in enumerate(pairs):
            M = np.full((len(eps), len(kls)), np.nan)
            for a, e in enumerate(eps):
                for b, k in enumerate(kls):
                    x = [r for r in rs if r["family"] == base and r["eps"] == e and r["kl_target"] == k]
                    y = [r for r in rs if r["family"] == cen and r["eps"] == e and r["kl_target"] == k]
                    if x and y:
                        M[a, b] = math.log10(y[0]["mse"] / x[0]["mse"])
            lim = float(np.nanmax(np.abs(M))) if np.isfinite(M).any() else 1.0
            lim = lim if lim > 0 else 1.0
            ax = axes[i, j]
            im = ax.imshow(M, origin="lower", cmap=_diverging_cmap(), vmin=-lim, vmax=lim, aspect="auto")
            for a in range(len(eps)):
                for b in range(len(kls)):
                    if np.isfinite(M[a, b]):
                        ax.text(b, a, f"{M[a, b]:+.2f}", ha="center", va="center", fontsize=7, color=plotting.TEXT)
            ax.set_xticks(range(len(kls)), [f"{k:g}" for k in kls])
            ax.set_yticks(range(len(eps)), [f"{e:g}" for e in eps])
            ax.set_xlabel("KL(q || p) per context")
            ax.set_ylabel("baseline error RMS eps (b = V^q + eps e)")
            ax.set_title(f"{title}, {kind}: log10 MSE ratio")
            ax.grid(False)
            fig.colorbar(im, ax=ax, shrink=0.9).set_label("log10 MSE ratio (< 0: centering helps)", fontsize=8)
    fig.suptitle("Critic error x action mismatch (exact; batch MSE vs g*)", color=plotting.TEXT)
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def _fig_optimizer(recs, path: Path, optimizers) -> str:
    plt, plotting = _plt()
    cases = list(dict.fromkeys((r["case"], r["baseline"]) for r in recs))
    cases = [c for c in cases if c[0] == "counterexample"] + [c for c in cases if c[0] != "counterexample"
                                                              and c[1] == "vq"]
    fams = list(dict.fromkeys(r["family"] for r in recs))
    fig, axes = plt.subplots(2, len(cases), figsize=(4.2 * len(cases), 7), constrained_layout=True, squeeze=False)
    width = 0.8 / len(optimizers)
    for j, (case, bl) in enumerate(cases):
        for i, (key, ylab) in enumerate((("kl_step_dJ", "exact dJ, matched-KL step"),
                                         ("norm_step_dJ", "exact dJ, fixed parameter-norm step"))):
            ax = axes[i, j]
            for k, opt in enumerate(optimizers):
                vals = []
                for fam in fams:
                    x = [r for r in recs if r["case"] == case and r["baseline"] == bl and r["family"] == fam
                         and r["optimizer"] == opt]
                    vals.append(x[0][key] if x else np.nan)
                ax.bar(np.arange(len(fams)) + (k - (len(optimizers) - 1) / 2) * width, vals, width * 0.9,
                       color=_OPT_COLORS[k % len(_OPT_COLORS)], label=opt)
            ax.axhline(0.0, color=plotting.TEXT2, lw=0.8)
            ax.set_xticks(range(len(fams)), [_fam_label(plotting, f) for f in fams])
            ax.set_ylabel(ylab)
            ax.set_title(f"{case}, baseline {bl}", fontsize=9)
    axes[0, 0].legend(loc="best")
    kl_t = recs[0]["kl_target"]
    fig.suptitle(f"One step on a frozen (p, q, baseline): matched KL = {kl_t:g}, norm step = {recs[0]['norm_step']:g}",
                 color=plotting.TEXT)
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def _fig_groups(group_recs, gvc: dict, path: Path) -> str:
    plt, plotting = _plt()
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    kind_colors = {"mean": "#2a78d6", "loo": "#eb6834", "corrected": "#1baf7a"}
    styles = ("-", "--", ":", "-.")
    rs = [g for g in group_recs if g.get("status") in ("exact", "mc")]
    combos = list(dict.fromkeys((g["n_actions"], g["estimator"]) for g in rs))
    for ci, (A, est) in enumerate(combos):
        for kind in GROUP_KINDS:
            x = sorted([g for g in rs if g["n_actions"] == A and g["estimator"] == est and g["kind"] == kind],
                       key=lambda g: g["group_size"])
            if not x:
                continue
            ns = [g["group_size"] for g in x]
            kw = dict(color=kind_colors[kind], ls=styles[ci % 4], marker="o", ms=4, lw=1.5)
            axes[0].errorbar(ns, [g["projection_ratio"] for g in x], yerr=[2 * g["projection_ratio_se"] for g in x],
                             **kw)
            pos = [g for g in x if g["batch_var"] > 0]  # n = 1 with the own-sample mean is identically zero
            axes[1].plot([g["group_size"] for g in pos], [g["batch_var"] for g in pos], **kw)
    ns_all = sorted({g["group_size"] for g in rs})
    axes[0].plot(ns_all, [(n - 1) / n for n in ns_all], color=plotting.TEXT2, lw=1, ls=":")
    handles = [Line2D([], [], color=kind_colors[k], lw=2, label=k) for k in GROUP_KINDS]
    handles += [Line2D([], [], color=plotting.TEXT2, lw=1, ls=":", label="(n-1)/n")]
    handles += [Line2D([], [], color=plotting.TEXT2, ls=styles[i % 4], lw=1.5, label=f"A={A}, {e}")
                for i, (A, e) in enumerate(combos)]
    axes[0].legend(handles=handles, fontsize=7, loc="lower right")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("same-context group size n")
    axes[0].set_ylabel("E[g] . target / |target|^2")
    axes[0].set_title("E[group update] / Cov_q(r, u) (exact; MC +-2SE)\nloo and corrected coincide sample by sample",
                      fontsize=9)
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("same-context group size n")
    axes[1].set_ylabel("tr Cov of the group update")
    axes[1].set_title("variance (n=1 own-sample mean: update is exactly 0)")
    resid = np.asarray(gvc["resid_population"])
    axes[2].bar(np.arange(len(resid)) - 0.2, resid, 0.38, color="#2a78d6", label="population: V^q(c) - mu")
    axes[2].bar(np.arange(len(resid)) + 0.2, np.asarray(gvc["resid_batch"]), 0.38, color="#eb6834",
                label=f"batch mean incl. own sample (n={gvc['batch_size']})")
    axes[2].axhline(0.0, color=plotting.TEXT2, lw=0.8)
    axes[2].set_xticks(range(len(resid)), [f"c={c}" for c in range(len(resid))])
    axes[2].set_ylabel("E[y - b | c] under global centering")
    axes[2].set_title(f"global centering leaves drift |E_d[(V^q-mu) m_1]| = {gvc['drift_norm']:.3g}\n"
                      "(exact SC with the same baseline removes it)", fontsize=9)
    axes[2].legend(fontsize=7)
    fig.suptitle("Same-context group baselines and global batch centering", color=plotting.TEXT)
    fig.savefig(path)
    plt.close(fig)
    return str(path)
