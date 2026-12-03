"""Exact truncated-tail identities for the weighted centre (full support, categorical, float64).

E_q[rho z] = 0  =>  m_w = E_q[min(rho, c) z] = -E_q[(rho - c)_+ z].
Per state, relative to exact IS:
    TIS    = IS - E_q[(Q - b)   (rho - c)_+ z]
    TIS SC = IS - E_q[(Q - V^q) (rho - c)_+ z]          (baseline independent)
    TIS - TIS SC = -(V^q - b) E_q[(rho - c)_+ z] = (V^q - b) m_w
So SC restores exactly the baseline-residual part of the truncated tail; with b = V^q, TIS == TIS SC.
In particular, if no action is clipped (rho <= c everywhere), m_w = 0 and TIS SC == TIS exactly.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sc_rl.estimators import categorical_actor_terms

TOL = 1e-10


def _expected_update(logits, logq, Q, b, weight, sc, cap):
    """sum_a q_a * grad[-A_a * surrogate_a] summed with signs so that it is the ascent direction."""
    A_n = logits.shape[-1]
    theta = logits.clone().requires_grad_(True)
    logp = torch.log_softmax(theta, -1).expand(A_n, A_n)
    acts = torch.arange(A_n)
    terms = categorical_actor_terms(logp, logq.expand(A_n, A_n), acts, weight, sc, cap)
    q = logq.exp()
    adv = (Q - b)
    loss = -(q * adv * terms.surrogate).sum()
    (g,) = torch.autograd.grad(loss, theta)
    return -g


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("cap", [1.0, 2.0, 5.0])
def test_truncated_tail_identities(seed, cap):
    g = torch.Generator().manual_seed(seed)
    A = 6
    logits = 2.0 * torch.randn(A, generator=g, dtype=torch.float64)
    logq = torch.log_softmax(2.0 * torch.randn(A, generator=g, dtype=torch.float64), -1)
    Q = torch.randn(A, generator=g, dtype=torch.float64)
    b = float(torch.randn((), generator=g, dtype=torch.float64))
    p = torch.softmax(logits, -1)
    q = logq.exp()
    rho = p / q
    z = torch.eye(A, dtype=torch.float64) - p[None, :]
    tail = (rho - cap).clamp(min=0)
    Vq = float(q @ Q)
    m_w = (q[:, None] * rho.clamp(max=cap)[:, None] * z).sum(0)
    tail_score = (q[:, None] * tail[:, None] * z).sum(0)
    assert torch.allclose(m_w, -tail_score, atol=TOL, rtol=0)

    is_ = _expected_update(logits, logq, Q, b, "is", False, cap)
    tis = _expected_update(logits, logq, Q, b, "tis", False, cap)
    tis_sc = _expected_update(logits, logq, Q, b, "tis", True, cap)
    tail_cov = (q[:, None] * ((Q - Vq) * tail)[:, None] * z).sum(0)
    tail_full = (q[:, None] * ((Q - b) * tail)[:, None] * z).sum(0)
    assert torch.allclose(tis, is_ - tail_full, atol=TOL, rtol=0)
    assert torch.allclose(tis_sc, is_ - tail_cov, atol=TOL, rtol=0)
    assert torch.allclose(tis - tis_sc, (Vq - b) * m_w, atol=TOL, rtol=0)
    # baseline independence of TIS SC; TIS == TIS SC when b = V^q
    assert torch.allclose(_expected_update(logits, logq, Q, b + 3.0, "tis", True, cap), tis_sc, atol=TOL, rtol=0)
    assert torch.allclose(_expected_update(logits, logq, Q, Vq, "tis", False, cap), tis_sc, atol=TOL, rtol=0)


def test_no_clipping_means_tis_sc_equals_tis_exactly():
    logits = torch.tensor([0.1, -0.2, 0.05, 0.0], dtype=torch.float64)
    logq = torch.log_softmax(torch.tensor([0.0, -0.1, 0.1, 0.05], dtype=torch.float64), -1)
    rho = torch.softmax(logits, -1) / logq.exp()
    assert float(rho.max()) < 2.0
    Q = torch.tensor([1.0, -2.0, 0.5, 3.0], dtype=torch.float64)
    a = _expected_update(logits, logq, Q, -7.0, "tis", False, 2.0)
    c = _expected_update(logits, logq, Q, -7.0, "tis", True, 2.0)
    pg_is = _expected_update(logits, logq, Q, -7.0, "is", False, 2.0)
    assert torch.allclose(a, c, atol=TOL, rtol=0) and torch.allclose(a, pg_is, atol=TOL, rtol=0)
