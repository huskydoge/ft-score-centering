"""Policy-gradient losses under a sampler/trainer likelihood mismatch.

The exact decoder samples (q); the trainer differentiates its own likelihood p (K-pass, replay
or exact). Every correction is REINFORCE with a detached weight, as in score centering's
losses.py (Marek et al., 2026, https://arxiv.org/abs/2609.20807): truncated IS weights the
sampled token by min(p/q, cap); score centering subtracts the expected score under the
effective sampling mass, sum_v sg(q_v w(p_v/q_v)) log p_v, which is the drift a mismatch adds.
Our vocabulary is small, so centering uses the sampler's full distribution (exact centering).
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from .critic import ppo_scale


@dataclass(frozen=True)
class Correction:
    tis: float | None = None  # truncated IS cap; None for no IS
    center: bool = False
    # How PPO's clip meets centering: "entry" gives every vocabulary entry its own PPO factor;
    # "token" multiplies the whole IS-centered score by the sampled token's factor.
    center_gate: str = "entry"


def group_advantages(rewards: Tensor, group: int, baseline: str = "group") -> Tensor:
    """GRPO: (r - group mean) / group std; groups whose rewards are all equal get zero.

    `batch` subtracts the batch mean and `none` nothing, both scaled by the batch std: weaker
    baselines that leave a per-prompt offset in the advantage, which score centering removes."""
    if baseline == "group":
        r = rewards.view(-1, group)
        centered = r - r.mean(1, keepdim=True)
        return (centered / r.std(1, keepdim=True).clamp_min(1e-6)).view(-1)
    centered = rewards - rewards.mean() if baseline == "batch" else rewards
    return centered / rewards.std().clamp_min(1e-6)


def policy_loss(train_logp: Tensor, sampler_logp: Tensor, tokens: Tensor, advantages: Tensor,
                correction: Correction) -> tuple[Tensor, dict]:
    """Summed token loss (callers divide by the batch's response tokens) and summed diagnostics.

    train_logp and sampler_logp are (batch, response, vocab) float32 log-probabilities, tokens
    (batch, response) the sampled response and advantages (batch,).
    """
    logp = train_logp.gather(-1, tokens[..., None])[..., 0]
    logq = sampler_logp.gather(-1, tokens[..., None])[..., 0]
    log_ratio = (logp - logq).detach()
    weight = torch.ones_like(logp)
    if correction.tis is not None:
        weight = log_ratio.clamp(max=20).exp().clamp(max=correction.tis)
    score = weight * logp
    if correction.center:
        p, q = train_logp.detach().exp(), sampler_logp.exp()
        mass = q if correction.tis is None else torch.minimum(p, correction.tis * q)
        score = score - (mass * train_logp).sum(-1)
    loss = -(advantages[:, None] * score).sum()
    diagnostics = {"abs_log_ratio": log_ratio.abs().sum(), "kl_sampler_trainer": (-log_ratio).sum(),
                   "clipped": (weight < log_ratio.exp() - 1e-6).float().sum() if correction.tis else torch.zeros(())}
    return loss, diagnostics


def topk_policy_loss(train_logp: Tensor, topk_ids: Tensor, topk_logq: Tensor, token_logq: Tensor, tokens: Tensor,
                     advantages: Tensor, mask: Tensor, correction: Correction,
                     old: tuple[Tensor, Tensor, Tensor] | None = None, clip: float = 0.2) -> tuple[Tensor, dict]:
    """policy_loss with the sampler's top-k head only, for a large vocabulary: score centering
    models the sampler's tail as the trainer's, rescaled to the tail mass (score centering's
    README, PyTorch snippet). `mask` (batch, response) selects the response tokens. Advantages
    are per sequence (batch,) or per token (batch, response).

    `old` makes the loss PPO's clipped surrogate: the trainer's log-probabilities before the
    batch's first update for the sampled token (batch, response), the sampler's head
    (batch, response, k) and the tail mass (batch, response). PPO's factor (critic.ppo_scale)
    multiplies the IS weight of every vocabulary entry, so centering subtracts the expected score
    under that effective weight; the tail takes the ratio of its masses (`center_gate: entry`).
    Entry gating zeroes the centering weight of entries past the clip while the rest keep theirs, so
    the centering term pushes mass toward entries already past the clip. `center_gate: token` instead
    multiplies the whole score, centered under the IS weights alone, by the sampled token's PPO
    factor: it stops at the clip like PPO, but is no longer drift-free once the clip binds.
    Returns the summed loss and summed diagnostics over masked tokens."""
    signs = advantages if advantages.dim() == 2 else advantages[:, None].expand_as(mask)

    def weight_fn(log_ratio, logp, old_logp, sign):
        w = log_ratio.clamp(max=20).exp()
        w = w.clamp(max=correction.tis) if correction.tis is not None else torch.ones_like(w)
        return w if old_logp is None else w * ppo_scale(logp, old_logp, sign, clip)

    old_token, old_head, old_tail = old if old is not None else (None, None, None)
    logp = train_logp.gather(-1, tokens[..., None])[..., 0]
    gate = None
    if old is not None and correction.center and correction.center_gate == "token":
        gate = ppo_scale(logp, old_token, signs, clip).detach()
        old_token, old_head, old_tail = None, None, None
    elif correction.center_gate not in ("entry", "token"):
        raise ValueError(f"center_gate must be entry or token, not {correction.center_gate}")
    log_ratio = (logp - token_logq).detach()
    token_weight = weight_fn(log_ratio, logp, old_token, signs).detach()
    score = token_weight * logp
    if correction.center:
        head_logp = train_logp.gather(-1, topk_ids)
        p_head, q_head = head_logp.detach().exp(), topk_logq.exp()
        p_tail = (1 - p_head.sum(-1)).clamp_min(1e-6)
        q_tail = (1 - q_head.sum(-1)).clamp_min(1e-6)
        rho = q_tail / p_tail
        alpha = rho * weight_fn(-rho.log(), p_tail.log(), old_tail, signs)
        head_weight = weight_fn(head_logp.detach() - topk_logq, head_logp.detach(), old_head, signs[..., None])
        residual = q_head * head_weight - alpha[..., None] * p_head
        score = score - (residual.detach() * head_logp).sum(-1)
    if gate is not None:
        score = gate * score
    m = mask.float()
    per_token = advantages if advantages.dim() == 2 else advantages[:, None]
    loss = -(per_token * score * m).sum()
    clipped = ((log_ratio.clamp(max=20).exp() > correction.tis + 1e-6).float() if correction.tis is not None
               else torch.zeros_like(m))
    diagnostics = {"abs_log_ratio": (log_ratio.abs() * m).sum(), "kl_sampler_trainer": (-log_ratio * m).sum(),
                   "clipped": (clipped * m).sum()}
    if old is not None:
        diagnostics["ppo_clipped"] = ((ppo_scale(logp, old[0], signs, clip) == 0) * m).sum()
    return loss, diagnostics
