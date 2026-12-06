"""Policy-gradient estimators: PG, IS, TIS and (weighted) score centering.

Notation (PROPOSAL.md section 2): learner p_theta, behavior q, score
z = grad log p, ratio rho = p/q, weight w = f(rho) in {1, min(rho, cap), rho}.

    m_w(s)   = E_{a~q}[w(s,a) z(s,a)]
    SC update = A (w z - m_w)

Every function returns a per-sample *surrogate* s_i whose gradient is
w_i z_i - [sc] m_w(s_i).  Trainers form  loss = -sum_i sg(c_i) s_i  with
c_i = gamma^t A_i / (B Z_H).  A, q and all weights are detached here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

WEIGHT_KINDS = ("none", "tis", "is")
LOG_2PI = math.log(2.0 * math.pi)


class SupportError(RuntimeError):
    """Behavior took an action the learner gives zero probability (or vice versa)."""


def importance_weight(log_ratio: torch.Tensor, kind: str, cap: float) -> torch.Tensor:
    """w = f(rho) from a detached log-ratio. Always returns a detached tensor."""
    log_ratio = log_ratio.detach()
    if kind == "none":
        return torch.ones_like(log_ratio)
    ratio = log_ratio.exp()
    if kind == "tis":
        return ratio.clamp(max=cap)
    if kind == "is":
        return ratio
    raise ValueError(f"unknown weight kind {kind!r}")


# ----------------------------------------------------------------------------
# Categorical
# ----------------------------------------------------------------------------


def masked_log_softmax(logits: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
    if valid is None:
        return torch.log_softmax(logits, dim=-1)
    if not bool(valid.any(-1).all()):
        raise SupportError("a state has no valid action")
    return torch.log_softmax(logits.masked_fill(~valid, float("-inf")), dim=-1)


@dataclass
class ActorTerms:
    main: torch.Tensor        # sg(w_a) log p(a|s)                 [N]
    correction: torch.Tensor  # C_w(s), zero tensor when SC is off   [N]
    weight: torch.Tensor      # chosen-action weight (detached)      [N]
    ratio: torch.Tensor       # chosen-action raw rho (detached)     [N]
    support_gap: torch.Tensor  # learner mass on actions with q=0    [N] (zeros for Gaussian)

    @property
    def surrogate(self) -> torch.Tensor:
        return self.main - self.correction


def categorical_actor_terms(
    logp: torch.Tensor,
    logq: torch.Tensor,
    actions: torch.Tensor,
    weight_kind: str = "none",
    use_sc: bool = False,
    cap: float = 2.0,
) -> ActorTerms:
    """Discrete SC surrogate with the full sum over actions (no top-k).

    logp: [N, A] current learner log-probs (keeps grad); -inf on invalid actions.
    logq: [N, A] behavior log-probs actually used for sampling; -inf where q=0.
    actions: [N] long.

    surrogate = sg(w_a) log p(a) - [sc] sum_b sg(q_b w_b) log p(b).
    Actions with q_b = 0 contribute exactly zero to the centre (no epsilon), and
    the learner mass on them is reported as `support_gap` rather than hidden.
    """
    logq = logq.detach()
    a = actions.long()[:, None]
    chosen_logp = logp.gather(-1, a).squeeze(-1)
    chosen_logq = logq.gather(-1, a).squeeze(-1)
    if not bool(torch.isfinite(chosen_logq).all()):
        raise SupportError("recorded behavior probability of a sampled action is zero")
    if not bool(torch.isfinite(chosen_logp).all()):
        raise SupportError("learner assigns zero probability to a sampled behavior action")

    p_det = logp.detach().exp()
    q = logq.exp()
    q_pos = q > 0
    support_gap = torch.where(q_pos, torch.zeros_like(p_det), p_det).sum(-1)

    chosen_ratio = (chosen_logp.detach() - chosen_logq).exp()
    chosen_w = importance_weight(chosen_logp.detach() - chosen_logq, weight_kind, cap)
    main = chosen_w * chosen_logp

    if use_sc:
        log_ratio_all = torch.where(q_pos, logp.detach() - logq, torch.zeros_like(logq))
        w_all = importance_weight(log_ratio_all, weight_kind, cap)
        qw = torch.where(q_pos, q * w_all, torch.zeros_like(q)).detach()
        # explicit 0 * (-inf) handling: masked learner actions with qw = 0 contribute 0
        safe_logp = torch.where(qw > 0, logp, torch.zeros_like(logp))
        if bool(((qw > 0) & ~torch.isfinite(logp.detach())).any()):
            raise SupportError("behavior puts mass on an action the learner masks out")
        correction = (qw * safe_logp).sum(-1)
    else:
        correction = torch.zeros_like(main)
    return ActorTerms(main, correction, chosen_w.detach(), chosen_ratio.detach(), support_gap.detach())


def categorical_kl(logq: torch.Tensor, logp: torch.Tensor) -> torch.Tensor:
    """KL(q || p) per row, summing only where q > 0. +inf if p = 0 where q > 0."""
    q = logq.exp()
    pos = q > 0
    diff = torch.where(pos, logq - logp, torch.zeros_like(logq))
    return torch.where(pos, q * diff, torch.zeros_like(q)).sum(-1)


def categorical_entropy(logp: torch.Tensor) -> torch.Tensor:
    p = logp.exp()
    # mask log p before the product: where(p > 0, p * logp, 0) back-propagates 0 * (-inf) = NaN on masked actions
    safe_logp = torch.where(p > 0, logp, torch.zeros_like(logp))
    return -(p * safe_logp).sum(-1)


# ----------------------------------------------------------------------------
# Diagonal Gaussian in latent (pre-tanh) space
# ----------------------------------------------------------------------------


def gaussian_logprob(u: torch.Tensor, mu: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    """Diagonal Gaussian log density summed over the last dim; broadcasts."""
    z = (u - mu) * torch.exp(-log_std)
    return -0.5 * (z.pow(2) + 2.0 * log_std + LOG_2PI).sum(-1)


def gaussian_cross_entropy_center(
    mu_p: torch.Tensor, log_std_p: torch.Tensor, mu_q: torch.Tensor, log_std_q: torch.Tensor
) -> torch.Tensor:
    """C_1(s) = E_{u~q} log p(u|s), analytic. grad_theta C_1 = m_1(s) = E_q[z]."""
    mu_q = mu_q.detach()
    var_q = torch.exp(2.0 * log_std_q.detach())
    var_p = torch.exp(2.0 * log_std_p)
    return -0.5 * (LOG_2PI + 2.0 * log_std_p + (var_q + (mu_q - mu_p).pow(2)) / var_p).sum(-1)


def gaussian_kl(mu_q, log_std_q, mu_p, log_std_p) -> torch.Tensor:
    """KL(q || p) for diagonal Gaussians, summed over dims."""
    var_q = torch.exp(2.0 * log_std_q)
    var_p = torch.exp(2.0 * log_std_p)
    return (log_std_p - log_std_q + (var_q + (mu_q - mu_p).pow(2)) / (2.0 * var_p) - 0.5).sum(-1)


def gaussian_entropy(log_std: torch.Tensor) -> torch.Tensor:
    return (log_std + 0.5 * (LOG_2PI + 1.0)).sum(-1)


def gaussian_actor_terms(
    mu_p: torch.Tensor,
    log_std_p: torch.Tensor,
    mu_q: torch.Tensor,
    log_std_q: torch.Tensor,
    u: torch.Tensor,
    weight_kind: str = "none",
    use_sc: bool = False,
    cap: float = 2.0,
    aux_eps: torch.Tensor | None = None,
    center_mode: str = "cv",
) -> ActorTerms:
    """Gaussian SC surrogate on latent actions u (the shared tanh Jacobian cancels).

    weight none  : C = C_1 (analytic cross entropy).
    weight tis   : center_mode "cv"     -> C = C_1 + mean_j sg(w(u'_j) - 1) log p(u'_j)
                   center_mode "direct" -> C = mean_j sg(w(u'_j)) log p(u'_j)   (diagnostic)
                   u'_j = mu_q + sigma_q * eps_j, eps from an independent aux stream,
                   never the reward-producing action.
    weight is    : m_rho = E_p[z] = 0, so C = 0 exactly (no Monte Carlo noise).
    aux_eps: [N, K, d] standard normal draws.
    """
    mu_q = mu_q.detach()
    log_std_q = log_std_q.detach()
    u = u.detach()
    logp_u = gaussian_logprob(u, mu_p, log_std_p)
    logq_u = gaussian_logprob(u, mu_q, log_std_q)
    log_ratio = logp_u.detach() - logq_u
    w = importance_weight(log_ratio, weight_kind, cap)
    main = w * logp_u
    zeros = torch.zeros_like(main)

    if not use_sc or weight_kind == "is":
        correction = zeros
    elif weight_kind == "none":
        correction = gaussian_cross_entropy_center(mu_p, log_std_p, mu_q, log_std_q)
    elif weight_kind == "tis":
        if aux_eps is None:
            raise ValueError("TIS SC with a Gaussian policy needs auxiliary samples (aux_eps)")
        aux_u = (mu_q[:, None, :] + torch.exp(log_std_q)[:, None, :] * aux_eps).detach()
        logp_aux = gaussian_logprob(aux_u, mu_p[:, None, :], _expand_ls(log_std_p, aux_u))
        logq_aux = gaussian_logprob(aux_u, mu_q[:, None, :], _expand_ls(log_std_q, aux_u))
        w_aux = importance_weight(logp_aux.detach() - logq_aux, weight_kind, cap)
        if center_mode == "cv":
            correction = gaussian_cross_entropy_center(mu_p, log_std_p, mu_q, log_std_q) + (
                (w_aux - 1.0).detach() * logp_aux
            ).mean(-1)
        elif center_mode == "direct":
            correction = (w_aux.detach() * logp_aux).mean(-1)
        else:
            raise ValueError(center_mode)
    else:
        raise ValueError(weight_kind)
    return ActorTerms(main, correction, w.detach(), log_ratio.exp().detach(), zeros.detach())


def _expand_ls(log_std: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    # log_std is [N, d] or [d]; aux tensors are [N, K, d]
    if log_std.dim() == 2:
        return log_std[:, None, :]
    return log_std


# ----------------------------------------------------------------------------
# tanh-squashed actions
# ----------------------------------------------------------------------------


def tanh_log_det_jacobian(u: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """log |da/du| for a = scale * tanh(u) + bias, summed over dims (parameter-free)."""
    log1m_tanh2 = 2.0 * (math.log(2.0) - u - torch.nn.functional.softplus(-2.0 * u))
    return (torch.log(scale) + log1m_tanh2).sum(-1)


def squash(u: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return scale * torch.tanh(u) + bias


# ----------------------------------------------------------------------------
# Batch-level diagnostics
# ----------------------------------------------------------------------------


def ess(weights: torch.Tensor) -> float:
    """(sum w)^2 / sum w^2 ; equals N for constant weights."""
    w = weights.detach().double()
    den = (w * w).sum()
    return float((w.sum() ** 2 / den).item()) if den > 0 else float("nan")


def quantiles(x: torch.Tensor, qs=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)) -> dict[str, float]:
    x = x.detach().double().flatten()
    vals = torch.quantile(x, torch.tensor(qs, dtype=torch.float64, device=x.device))
    return {f"q{int(round(q * 100)):02d}": float(v) for q, v in zip(qs, vals)}
