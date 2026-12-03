"""NumPy reference checks for the score-centering identities in PROPOSAL.md.

The original task package referenced this file but did not ship it; it was
reconstructed from PROPOSAL.md sections 2-3 and 7.  It checks mathematical
identities and counterexamples only.  Nothing here is an RL training result.

Run:  python reference/oracle_checks.py [--out reference/oracle_checks_result.json]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

TOL = 1e-10


def softmax(x):
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(x - x.max())
    return e / e.sum()


def tabular_scores(p):
    """z[a] = grad_logits log p(a) = e_a - p   (rows indexed by action)."""
    n = len(p)
    return np.eye(n) - p[None, :]


def three_action_counterexample():
    r = np.array([0.0, 1.0, 2.0])
    p = np.array([0.01, 0.50, 0.49])
    q = np.array([0.49, 0.50, 0.01])
    z = tabular_scores(p)
    g_true = (p[:, None] * (r - p @ r)[:, None] * z).sum(0)
    m1 = (q[:, None] * z).sum(0)
    g_sc = (q[:, None] * r[:, None] * (z - m1[None, :])).sum(0)
    # closed forms
    g_true_cf = p * (r - p @ r)
    g_sc_cf = q * (r - q @ r)
    dot = float(g_true @ g_sc)
    cos = dot / (np.linalg.norm(g_true) * np.linalg.norm(g_sc))
    theta = np.log(p)
    step = 1e-3
    j0 = float(softmax(theta) @ r)
    j1 = float(softmax(theta + step * g_sc) @ r)
    fisher = np.diag(p) - np.outer(p, p)
    npg_inner = float(g_true @ np.linalg.pinv(fisher) @ g_sc)
    var_q = float(q @ r**2 - (q @ r) ** 2)
    return {
        "g_true": g_true.tolist(),
        "g_sc": g_sc.tolist(),
        "closed_form_error": float(
            max(np.abs(g_true - g_true_cf).max(), np.abs(g_sc - g_sc_cf).max())),
        "dot": dot,
        "cosine": float(cos),
        "J_before": j0,
        "J_after_sc_step_0.001": j1,
        "J_change": j1 - j0,
        "npg_inner_product": npg_inner,
        "var_q_r": var_q,
        "npg_identity_error": abs(npg_inner - var_q),
    }


def exact_is_center_zero(rng, n_actions=8):
    p = softmax(rng.normal(size=n_actions))
    q = softmax(rng.normal(size=n_actions))
    z = tabular_scores(p)
    rho = p / q
    m_rho = (q[:, None] * rho[:, None] * z).sum(0)
    return float(np.abs(m_rho).max())


def weighted_vs_bare_center(rng, n_actions=5, cap=2.0):
    """E_q[w z] differs from E_q[w] * E_q[z] in general."""
    p = softmax(2 * rng.normal(size=n_actions))
    q = softmax(2 * rng.normal(size=n_actions))
    z = tabular_scores(p)
    w = np.minimum(p / q, cap)
    m_w = (q[:, None] * w[:, None] * z).sum(0)
    m_1 = (q[:, None] * z).sum(0)
    wrong = (q @ w) * m_1
    return float(np.linalg.norm(m_w - wrong))


def conditional_baseline_identity(rng, n_actions=6, cap=2.0):
    p = softmax(rng.normal(size=n_actions))
    q = softmax(rng.normal(size=n_actions))
    Q = rng.normal(size=n_actions)
    b = 0.7  # arbitrary state baseline
    z = tabular_scores(p)
    w = np.minimum(p / q, cap)
    wz = w[:, None] * z
    m_w = (q[:, None] * wz).sum(0)
    lhs = (q[:, None] * (Q - b)[:, None] * wz).sum(0)
    Vq = q @ Q
    cov = (q[:, None] * (Q - Vq)[:, None] * (wz - m_w[None, :])).sum(0)
    rhs = cov + (Vq - b) * m_w
    sc = (q[:, None] * (Q - b)[:, None] * (wz - m_w[None, :])).sum(0)
    return float(np.abs(lhs - rhs).max()), float(np.abs(sc - cov).max())


def acer_identity(rng, n_actions=6, c=2.0):
    p = softmax(2 * rng.normal(size=n_actions))
    q = softmax(2 * rng.normal(size=n_actions))
    A = rng.normal(size=n_actions)
    z = tabular_scores(p)
    rho = p / q
    lhs = (q[:, None] * (np.minimum(rho, c) * A)[:, None] * z).sum(0)
    lhs += (p[:, None] * (np.maximum(1 - c / rho, 0) * A)[:, None] * z).sum(0)
    rhs = (q[:, None] * (rho * A)[:, None] * z).sum(0)
    return float(np.abs(lhs - rhs).max())


def gaussian_center_fd(rng, dim=3):
    mu_p, ls_p = rng.normal(size=dim), 0.3 * rng.normal(size=dim)
    mu_q, ls_q = rng.normal(size=dim), 0.3 * rng.normal(size=dim)

    def c1(mu, ls):
        sp2, sq2 = np.exp(2 * ls), np.exp(2 * ls_q)
        return -0.5 * np.sum(np.log(2 * np.pi) + 2 * ls + (sq2 + (mu_q - mu) ** 2) / sp2)

    # analytic gradient of C1 equals E_q[z]
    sp2, sq2 = np.exp(2 * ls_p), np.exp(2 * ls_q)
    g_mu = (mu_q - mu_p) / sp2
    g_ls = -1 + (sq2 + (mu_q - mu_p) ** 2) / sp2
    h = 1e-6
    fd_mu = np.array([(c1(mu_p + h * e, ls_p) - c1(mu_p - h * e, ls_p)) / (2 * h) for e in np.eye(dim)])
    fd_ls = np.array([(c1(mu_p, ls_p + h * e) - c1(mu_p, ls_p - h * e)) / (2 * h) for e in np.eye(dim)])
    return float(max(np.abs(g_mu - fd_mu).max(), np.abs(g_ls - fd_ls).max()))


def group_mean_redundancy(rng, n_actions=4, n=8):
    """Same-context sample-mean reward baseline makes an added common center vanish."""
    p = softmax(rng.normal(size=n_actions))
    q = softmax(rng.normal(size=n_actions))
    z = tabular_scores(p)
    acts = rng.choice(n_actions, size=n, p=q)
    r = rng.normal(size=n)
    adv = r - r.mean()
    m = (q[:, None] * z).sum(0)
    g_plain = (adv[:, None] * z[acts]).sum(0) / n
    g_sc = (adv[:, None] * (z[acts] - m[None, :])).sum(0) / n
    return float(np.abs(g_plain - g_sc).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(Path(__file__).with_name("oracle_checks_result.json")))
    args = ap.parse_args()
    rng = np.random.default_rng(20261022)
    ce = three_action_counterexample()
    res = {
        "note": "Numerical checks of mathematical identities; not RL training results.",
        "numpy_version": np.__version__,
        "three_action_counterexample": ce,
        "exact_is_center_max_abs": exact_is_center_zero(rng),
        "weighted_center_minus_wrong_product_norm": weighted_vs_bare_center(rng),
        "conditional_baseline_identity_error": conditional_baseline_identity(rng)[0],
        "sc_equals_covariance_error": conditional_baseline_identity(rng)[1],
        "acer_identity_error": acer_identity(rng),
        "gaussian_center_fd_error": gaussian_center_fd(rng),
        "group_mean_redundancy_error": group_mean_redundancy(rng),
    }
    checks = {
        "counterexample_dot": abs(ce["dot"] - (-0.05005792)) < 1e-8,
        "counterexample_cosine": abs(ce["cosine"] - (-0.40783014)) < 1e-8,
        "counterexample_return_decreases": ce["J_change"] < 0 and abs(ce["J_after_sc_step_0.001"] - 1.47994994) < 1e-8,
        "npg_identity": ce["npg_identity_error"] < TOL and abs(ce["var_q_r"] - 0.2696) < TOL,
        "exact_is_center_zero": res["exact_is_center_max_abs"] < TOL,
        "weighted_center_differs_from_product": res["weighted_center_minus_wrong_product_norm"] > 1e-3,
        "conditional_baseline_identity": res["conditional_baseline_identity_error"] < TOL,
        "sc_equals_covariance": res["sc_equals_covariance_error"] < TOL,
        "acer_identity": res["acer_identity_error"] < TOL,
        "gaussian_center_fd": res["gaussian_center_fd_error"] < 1e-7,
        "group_mean_redundancy": res["group_mean_redundancy_error"] < TOL,
    }
    res["checks"] = checks
    res["all_passed"] = all(checks.values())
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    for k, v in checks.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    print(f"dot={ce['dot']:.8f} cos={ce['cosine']:.8f} J: {ce['J_before']:.8f} -> {ce['J_after_sc_step_0.001']:.8f}"
          f"  npg={ce['npg_inner_product']:.10f} varq={ce['var_q_r']:.10f}")
    raise SystemExit(0 if res["all_passed"] else 1)


if __name__ == "__main__":
    main()
