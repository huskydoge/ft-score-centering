"""PPO's learned critic for the nanochat FBT: a value head on the exact decoder's states, and GAE.

The head reads the detached top-layer state that produces each response token, so the critic
adds no forward pass and its loss never reaches the policy. It starts at zero, which makes the
first updates baseline-free: the untrained critic whose offset score centering should remove.
Rewards are terminal and sparse; GAE with `gamma` and `lam` spreads them over the response.
"""

import torch
from torch import Tensor, nn

from .nanochat_fbt import norm


class ValueHead(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, states: Tensor) -> Tensor:
        """states (batch, response, dim) -> values (batch, response)."""
        return self.linear(norm(states.detach().float()))[..., 0]


def response_states(states: Tensor, width: int, length: int) -> Tensor:
    """The rollout's states (every consumed position) -> the state predicting each response token."""
    return states[:, width - 1:width - 1 + length]


def gae(values: Tensor, rewards: Tensor, mask: Tensor, gamma: float, lam: float) -> tuple[Tensor, Tensor]:
    """Token advantages and returns for a terminal reward on each response's last masked token.

    values and mask are (batch, response), rewards (batch,). The value after the last token is 0."""
    m = mask.float()
    last = mask.long().cumsum(1).argmax(1)
    reward = torch.zeros_like(values).scatter(1, last[:, None], rewards[:, None].to(values.dtype))
    next_mask = torch.cat([m[:, 1:], torch.zeros_like(m[:, :1])], 1)
    following = torch.cat([values[:, 1:], torch.zeros_like(values[:, :1])], 1) * next_mask
    delta = (reward + gamma * following - values) * m
    advantages = torch.zeros_like(values)
    running = torch.zeros_like(values[:, 0])
    for t in reversed(range(values.shape[1])):
        running = delta[:, t] + gamma * lam * running * m[:, t]
        advantages[:, t] = running
    advantages = advantages * m
    return advantages, (advantages + values) * m


def whiten(advantages: Tensor, mask: Tensor) -> Tensor:
    """Masked token advantages scaled to unit std over the batch, keeping the critic's offset.

    Unlike PPO's usual whitening, the mean is not subtracted: a global mean subtraction would be
    a batch baseline and hide how good the critic is."""
    values = advantages[mask]
    return advantages / values.std().clamp_min(1e-6) * mask


def ppo_scale(logp: Tensor, old_logp: Tensor, advantages: Tensor, clip: float) -> Tensor:
    """Per-token detached factor turning a score-function loss into PPO's clipped surrogate.

    d/dθ min(r A, clip(r) A) = r A ∇log p where the unclipped term is the minimum, else 0, with
    r = p / p_old. At the first epoch r = 1 and the factor is 1."""
    ratio = (logp - old_logp).detach().exp()
    clipped = ((advantages > 0) & (ratio > 1 + clip)) | ((advantages < 0) & (ratio < 1 - clip))
    return ratio * (~clipped)
