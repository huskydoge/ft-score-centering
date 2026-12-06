"""Small MLP actors (categorical, tanh-Gaussian) and an independent critic."""

from __future__ import annotations

import copy
import hashlib
import io
import math

import numpy as np
import torch
from torch import nn

from .estimators import gaussian_logprob, masked_log_softmax, squash, tanh_log_det_jacobian


def mlp(in_dim: int, hidden: list[int], out_dim: int, out_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden:
        lin = nn.Linear(d, h)
        nn.init.orthogonal_(lin.weight, math.sqrt(2.0))
        nn.init.zeros_(lin.bias)
        layers += [lin, nn.Tanh()]
        d = h
    head = nn.Linear(d, out_dim)
    nn.init.orthogonal_(head.weight, out_gain)
    nn.init.zeros_(head.bias)
    layers.append(head)
    return nn.Sequential(*layers)


def n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


class CategoricalActor(nn.Module):
    kind = "categorical"

    def __init__(self, obs_dim: int, n_actions: int, hidden: list[int]):
        super().__init__()
        self.obs_dim, self.n_actions = obs_dim, n_actions
        self.net = mlp(obs_dim, hidden, n_actions, out_gain=0.01)

    def forward(self, obs: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        """Returns log-probabilities [N, A] (-inf on invalid actions)."""
        return masked_log_softmax(self.net(obs), valid)


class TanhGaussianActor(nn.Module):
    """Diagonal Gaussian over latent u; env action a = scale * tanh(u) + bias.

    log std is a state-independent trainable vector, clamped to a common range;
    the fraction of clamped dims is reported by the trainer.
    """

    kind = "gaussian"

    def __init__(self, obs_dim: int, act_dim: int, hidden: list[int], log_std_init: float,
                 log_std_range: tuple[float, float], action_low: np.ndarray, action_high: np.ndarray):
        super().__init__()
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.mean_net = mlp(obs_dim, hidden, act_dim, out_gain=0.01)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std_init)))
        self.log_std_min, self.log_std_max = map(float, log_std_range)
        low = torch.as_tensor(action_low, dtype=torch.float32)
        high = torch.as_tensor(action_high, dtype=torch.float32)
        self.register_buffer("action_scale", (high - low) / 2.0)
        self.register_buffer("action_bias", (high + low) / 2.0)

    def clamped_log_std(self) -> torch.Tensor:
        return self.log_std.clamp(self.log_std_min, self.log_std_max)

    def log_std_at_bound(self) -> float:
        ls = self.log_std.detach()
        return float(((ls <= self.log_std_min) | (ls >= self.log_std_max)).float().mean())

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu = self.mean_net(obs)
        return mu, self.clamped_log_std().expand_as(mu)

    def to_action(self, u: torch.Tensor) -> torch.Tensor:
        return squash(u, self.action_scale, self.action_bias)

    def action_logprob(self, u: torch.Tensor, mu: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
        """log density of the env action a = squash(u), via the change of variables."""
        return gaussian_logprob(u, mu, log_std) - tanh_log_det_jacobian(u, self.action_scale)


class Critic(nn.Module):
    def __init__(self, obs_dim: int, hidden: list[int]):
        super().__init__()
        self.net = mlp(obs_dim, hidden, 1, out_gain=1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


def state_hash(module: nn.Module) -> str:
    buf = io.BytesIO()
    for k, v in sorted(module.state_dict().items()):
        buf.write(k.encode())
        buf.write(v.detach().cpu().contiguous().numpy().tobytes())
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]


def frozen_copy(module: nn.Module) -> nn.Module:
    m = copy.deepcopy(module)
    for p in m.parameters():
        p.requires_grad_(False)
    m.eval()
    return m
