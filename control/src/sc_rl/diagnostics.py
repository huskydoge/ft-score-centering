"""Batch diagnostics shared by trainers and oracle analyses."""

from __future__ import annotations

import math

import numpy as np
import torch


def kl_summary(name: str, kl: torch.Tensor) -> dict:
    """mean / median / p95 / max of a per-state KL vector (inf kept explicit)."""
    k = kl.detach().double().flatten()
    finite = torch.isfinite(k)
    out = {f"{name}_mean": float(k.mean()), f"{name}_inf_fraction": float((~finite).double().mean())}
    kf = k[finite]
    if kf.numel():
        out[f"{name}_median"] = float(kf.median())
        out[f"{name}_p95"] = float(torch.quantile(kf, 0.95))
        out[f"{name}_max"] = float(kf.max())
    return out


def params_vector(module: torch.nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in module.parameters()]).clone()


def cosine(a: np.ndarray, b: np.ndarray, tiny: float = 1e-12) -> float:
    """Cosine; NaN (undefined) when either norm is below `tiny` -- no epsilon-made angles."""
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < tiny or nb < tiny:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def bias_var_mse(samples: np.ndarray, target: np.ndarray) -> dict:
    """samples [n, d] of a per-batch estimator; population bias^2, variance (trace), MSE."""
    mean = samples.mean(0)
    bias = mean - target
    var = float(((samples - mean) ** 2).sum(1).mean())
    return {"bias_norm": float(np.linalg.norm(bias)), "variance": var, "mse": float(np.linalg.norm(bias) ** 2 + var),
            "cosine_mean": cosine(mean, target)}


def ess_np(w: np.ndarray) -> float:
    w = np.asarray(w, dtype=np.float64)
    d = float((w * w).sum())
    return float(w.sum() ** 2 / d) if d > 0 else math.nan
