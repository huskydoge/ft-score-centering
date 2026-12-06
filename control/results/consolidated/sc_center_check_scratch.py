"""Scratch numerical check that the control trainer's SC-on update subtracts A_t m_w(s_t), m_w(s) = E_q[w z | s].

Not part of src/.  Builds FollowupTrainer objects from configs/next_phase/experiment_matrix.yaml (no env steps, no
training), feeds a synthetic batch to the trainer's own actor_terms + actor_step, and compares the SC-on minus
SC-off actor gradient against an independent reference:
  * categorical: explicit enumeration  sum_b q_b min(p_b/q_b, c) grad log p_b(s_t)  (one autograd call per (t, b));
  * Gaussian: direct Monte Carlo of E_q[min(p/q, c) z] with the closed-form Gaussian score (no estimators.py code).
Also: V-trace rho-once check on a synthetic episode batch, and the wrong-centre alternative w_t E_q[z | s_t] for
discrimination.  Run:  OMP_NUM_THREADS=1 .venv/bin/python results/consolidated/sc_center_check_scratch.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch

from sc_rl.followup.config import ROOT, FURunSpec, load_matrix
from sc_rl.followup.trainer import FollowupTrainer
from sc_rl.estimators import categorical_entropy
from sc_rl.train_vtrace import batch_vtrace_targets

torch.set_num_threads(1)
DT = torch.float64
MATRIX = load_matrix(ROOT / "configs" / "next_phase" / "experiment_matrix.yaml")
TMP = tempfile.mkdtemp(prefix="sc_center_check_")


class CaptureOpt:
    """Stands in for Adam: records the gradient actor_step hands to the optimiser, never moves parameters."""

    def __init__(self, params):
        self.params, self.g = list(params), None

    def step(self):
        self.g = torch.cat([p.grad.detach().flatten().clone() for p in self.params])

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None


def trainer(task, method, lag, cap=None, seed=0):
    ov = {"actor_lr": 1e-3}
    if cap is not None:
        ov["tis_cap"] = cap
    spec = FURunSpec(f"chk.{task}.{method}.c{cap}.s{seed}", "test", "test", task, method, seed, lag, 10000, ov)
    tr = FollowupTrainer(spec, MATRIX, TMP)
    tr.cfg["actor_max_grad_norm"] = 1e300      # compare raw gradients (clip scale = 1 in both arms)
    tr.actor_opt = CaptureOpt(tr.actor.parameters())
    g = torch.Generator().manual_seed(1000 + seed)
    with torch.no_grad():                       # move the learner away from its near-uniform init
        for p in tr.actor.parameters():
            p.add_(0.4 * torch.randn(p.shape, generator=g, dtype=p.dtype))
    return tr


def step_grad(tr, use_sc, X, batch, v, coef):
    """Gradient of the trainer's loss for one arm (actor_terms + actor_step); aux stream restored by caller."""
    tr.use_sc = use_sc
    terms, ent, *_rest, ext = tr.actor_terms(X, batch, v, tr.cap)
    tr.actor_step(coef, terms, ent, ext)
    return tr.actor_opt.g, terms


def flat_grad(scalar, params):
    gs = torch.autograd.grad(scalar, params, retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for g, p in zip(gs, params)])


# ------------------------------------------------------------------------------------------------ categorical
def categorical_case(method, cap, N=64, seed=0):
    tr = trainer("lunar", method, 16, cap if method.startswith("tis") else None, seed)
    c = tr.cap
    rng = np.random.default_rng(seed)
    A = tr.actor.n_actions
    X = torch.as_tensor(rng.standard_normal((N, tr.actor.obs_dim)), dtype=DT)
    logq = torch.log_softmax(torch.as_tensor(1.5 * rng.standard_normal((N, A)), dtype=DT), -1)
    acts = np.array([rng.choice(A, p=np.exp(logq[i].numpy())) for i in range(N)])
    v = np.ones(N, bool)
    batch = SimpleNamespace(logq=logq.numpy(), action=acts)
    coef = torch.as_tensor(rng.standard_normal(N), dtype=DT)
    g_on, terms = step_grad(tr, True, X, batch, v, coef)
    g_off, _ = step_grad(tr, False, X, batch, v, coef)
    d_loss = g_on - g_off                                       # gradient of loss_on - loss_off

    params = list(tr.actor.parameters())
    logp = tr.actor(X)
    p, q = logp.detach().exp(), logq.exp()
    w_all = torch.clamp(p / q, max=c)
    m_w = torch.zeros(N, d_loss.numel(), dtype=DT)
    m_1 = torch.zeros_like(m_w)
    for t in range(N):
        for b in range(A):
            z = flat_grad(logp[t, b], params)
            m_w[t] += q[t, b] * w_all[t, b] * z
            m_1[t] += q[t, b] * z
    ref = (coef[:, None] * m_w).mean(0)                         # + mean_t A_t m_w(s_t)
    w_ch = torch.clamp((logp.detach().gather(-1, torch.as_tensor(acts)[:, None]).squeeze(-1)
                        - logq.gather(-1, torch.as_tensor(acts)[:, None]).squeeze(-1)).exp(), max=c)
    alt = (coef[:, None] * w_ch[:, None] * m_1).mean(0)         # wrong centre: A w (z - E_q z)
    # full SC-on gradient vs explicit -mean_t A_t (w_t z_t - m_w(s_t))
    zc = torch.stack([flat_grad(logp[t, acts[t]], params) for t in range(N)])
    full_ref = -(coef[:, None] * (w_ch[:, None] * zc - m_w)).mean(0) \
        + flat_grad(-tr.ent_coef * categorical_entropy(logp).mean(), params)     # trainer's entropy bonus
    tail = float(((p - c * q).clamp(min=0)).sum(-1).mean())
    return {"case": f"categorical lunar {method} cap={c}", "N": N, "A": A, "n_params": d_loss.numel(),
            "trainer_cap": c, "mean_tail_mass_E_q[(rho-c)+]": tail,
            "frac_actions_truncated": float((p / q > c).double().mean()),
            "norm_ref": float(ref.norm()),
            "max_abs_err_ascent_diff_vs_-meanA_m_w": float(((-d_loss) - (-ref)).abs().max()),
            "rel_err": float((d_loss - ref).norm() / ref.norm()),
            "max_abs_err_full_SC_on_grad": float((g_on - full_ref).abs().max()),
            "chosen_weight_matches_min_rho_c": float((terms.weight - w_ch).abs().max()),
            "rel_dist_to_wrong_centre_w*E_q[z]": float((d_loss - alt).norm() / ref.norm())}


# ------------------------------------------------------------------------------------------------ V-trace rho once
def vtrace_case(N_ep=6, H=12, seed=3):
    tr = trainer("lunar", "vtrace_sc", 16, None, seed)
    assert tr.algo == "vtrace" and tr.cap == 1.0, (tr.algo, tr.cap)
    rng = np.random.default_rng(seed)
    A = tr.actor.n_actions
    lens = rng.integers(4, H + 1, N_ep)
    v = np.zeros((N_ep, H), bool)
    for i, L in enumerate(lens):
        v[i, :L] = True
    obj = np.zeros_like(v)
    obj[np.arange(N_ep), lens - 1] = True
    n = int(v.sum())
    X = torch.as_tensor(rng.standard_normal((n, tr.actor.obs_dim)), dtype=DT)
    logq_v = torch.log_softmax(torch.as_tensor(1.5 * rng.standard_normal((n, A)), dtype=DT), -1)
    acts_v = np.array([rng.choice(A, p=np.exp(logq_v[i].numpy())) for i in range(n)])
    logq = np.zeros((N_ep, H, A))
    logq[v] = logq_v.numpy()
    action = np.zeros((N_ep, H), int)
    action[v] = acts_v
    batch = SimpleNamespace(logq=logq, action=action)
    with torch.no_grad():
        lp = tr.actor(X)
    chosen_lp = lp.gather(-1, torch.as_tensor(acts_v)[:, None]).squeeze(-1).numpy()
    log_rho = np.zeros((N_ep, H))
    log_rho[v] = chosen_lp - logq_v.gather(-1, torch.as_tensor(acts_v)[:, None]).squeeze(-1).numpy()
    r = rng.standard_normal((N_ep, H)) * v
    V = rng.standard_normal((N_ep, H)) * v
    c = tr.cfg
    vt = batch_vtrace_targets(r, v, obj, V, log_rho, tr.gamma, float(c["rho_bar"]), float(c["c_bar"]),
                              float(c["lambda"]), float(c["pg_rho_bar"]))
    A_used = torch.as_tensor(vt.q_minus_v[v], dtype=DT)        # exactly the trainer's coefficient
    g_off, terms = step_grad(tr, False, X, batch, v, A_used)
    g_on, _ = step_grad(tr, True, X, batch, v, A_used)
    params = list(tr.actor.parameters())
    logp = tr.actor(X)
    zc = torch.stack([flat_grad(logp[t, acts_v[t]], params) for t in range(n)])
    pg = torch.as_tensor(vt.pg_advantages[v], dtype=DT)
    g_ent = flat_grad(-tr.ent_coef * categorical_entropy(logp).mean(), params)
    off_ref = -(pg[:, None] * zc).mean(0) + g_ent               # native V-trace: pg_adv z, rho once
    off_twice = -((pg * terms.weight)[:, None] * zc).mean(0) + g_ent   # what rho-twice would give
    p, q = logp.detach().exp(), logq_v.exp()
    w_all = torch.clamp(p / q, max=1.0)
    m_w = torch.stack([sum(q[t, b] * w_all[t, b] * flat_grad(logp[t, b], params) for b in range(A))
                       for t in range(n)])
    ref = (A_used[:, None] * m_w).mean(0)
    return {"case": "categorical lunar vtrace_sc (pg_rho_bar = 1)", "n_valid": n, "trainer_cap": tr.cap,
            "max_abs_err_SC_off_vs_native_pg_adv_z": float((g_off - off_ref).abs().max()),
            "rel_dist_SC_off_vs_rho_twice": float((g_off - off_twice).norm() / off_ref.norm()),
            "max_abs_err_on_minus_off_vs_meanA_VT_m_w": float(((g_on - g_off) - ref).abs().max()),
            "rel_err_on_minus_off": float(((g_on - g_off) - ref).norm() / ref.norm()),
            "pg_adv_eq_w_times_A_VT": float(np.abs(vt.pg_advantages[v] - terms.weight.numpy() * vt.q_minus_v[v]).max())}


# ------------------------------------------------------------------------------------------------ Gaussian
def gaussian_case(cap, N=8, R=20000, M=2 ** 23, B=16, seed=5):
    tr = trainer("hopper", "tis_gae_sc", 4, cap, seed)
    c, K = tr.cap, tr.aux_k
    rng = np.random.default_rng(seed)
    d = tr.actor.act_dim
    X = torch.as_tensor(rng.standard_normal((N, tr.actor.obs_dim)), dtype=DT)
    with torch.no_grad():
        mu, ls = tr.actor(X)
    mu_q = mu + 0.6 * torch.as_tensor(rng.standard_normal((N, d)), dtype=DT) * ls.exp()
    ls_q = ls + 0.3 * torch.as_tensor(rng.standard_normal((N, d)), dtype=DT)
    u = mu_q + ls_q.exp() * torch.as_tensor(rng.standard_normal((N, d)), dtype=DT)
    v = np.ones(N, bool)
    batch = SimpleNamespace(mu_q=mu_q.numpy(), log_std_q=ls_q.numpy(), latent=u.numpy())
    coef = torch.as_tensor(rng.standard_normal(N), dtype=DT)
    # trainer estimate: R independent K-sample draws from the trainer's own aux stream
    t0 = time.time()
    diffs, ident = [], 0.0
    for i in range(R):
        st = tr.streams["aux"].bit_generator.state
        g_on, _ = step_grad(tr, True, X, batch, v, coef)
        tr.streams["aux"].bit_generator.state = st             # SC-off arm sees the same aux draw
        g_off, _ = step_grad(tr, False, X, batch, v, coef)
        diffs.append(g_on - g_off)
    D = torch.stack(diffs)
    est, se_est = D.mean(0), D.std(0) / np.sqrt(R)
    t_tr = time.time() - t0
    # independent reference: direct MC of E_q[min(p/q, c) z] with the closed-form Gaussian score
    gen = np.random.default_rng(10_000 + seed)
    mu_n, ls_n, muq_n, lsq_n = (x.numpy() for x in (mu, ls, mu_q, ls_q))
    sig, sigq = np.exp(ls_n), np.exp(lsq_n)
    gm = np.zeros((B, N, d))
    gl = np.zeros((B, N, d))
    for b in range(B):
        for t in range(N):
            e = gen.standard_normal((M // B, d))
            uu = muq_n[t] + sigq[t] * e
            zp = (uu - mu_n[t]) / sig[t]
            lw = (-0.5 * zp ** 2 - ls_n[t]).sum(1) - (-0.5 * e ** 2 - lsq_n[t]).sum(1)
            w = np.minimum(np.exp(lw), c)
            gm[b, t] = (w[:, None] * zp / sig[t]).mean(0)       # E_q[w d log p / d mu]
            gl[b, t] = (w[:, None] * (zp ** 2 - 1.0)).mean(0)   # E_q[w d log p / d log_std]
    params = list(tr.actor.parameters())
    mu_g, ls_g = tr.actor(X)
    refs = []
    for b in range(B):
        s = (coef[:, None] * (mu_g * torch.as_tensor(gm[b]) + ls_g * torch.as_tensor(gl[b]))).sum() / N
        refs.append(flat_grad(s, params))
    Rf = torch.stack(refs)
    ref, se_ref = Rf.mean(0), Rf.std(0) / np.sqrt(B)
    s2, s2q = (2 * ls).exp(), (2 * ls_q).exp()
    m1_mu, m1_ls = (mu_q - mu) / s2, (s2q + (mu_q - mu) ** 2) / s2 - 1.0    # analytic E_q[z] (no weight)
    alt = flat_grad((coef[:, None] * (mu_g * m1_mu + ls_g * m1_ls)).sum() / N, params)
    se = torch.sqrt(se_est ** 2 + se_ref ** 2)
    zsc = (est - ref) / se.clamp(min=1e-300)
    big = se > 0
    return {"case": f"gaussian hopper tis_gae_sc cap={c} K={K}", "N": N, "R_trainer_draws": R, "M_ref_per_state": M,
            "n_params": est.numel(), "trainer_seconds": round(t_tr, 1),
            "norm_ref": float(ref.norm()), "max_abs_err": float((est - ref).abs().max()),
            "max_combined_SE": float(se.max()), "rel_err_norm": float((est - ref).norm() / ref.norm()),
            "rel_SE_norm": float(se.norm() / ref.norm()),
            "max_abs_z": float(zsc[big].abs().max()), "rms_z": float(zsc[big].pow(2).mean().sqrt()),
            "frac_abs_z_gt_3": float((zsc[big].abs() > 3).double().mean()),
            "per_draw_rel_noise_(single K draw)": float(D.std(0).norm() / ref.norm()),
            "rel_gap_m_w_vs_unweighted_m_1": float((ref - alt).norm() / ref.norm()),
            "rel_dist_est_to_m_1_alternative": float((est - alt).norm() / ref.norm())}


def gaussian_m1_exact(seed=7, N=6):
    """Analytic cross-entropy centre: grad C_1 = E_q[z] checked against closed form (mu, log_std paths)."""
    from sc_rl.estimators import gaussian_cross_entropy_center
    rng = np.random.default_rng(seed)
    d = 3
    mu = torch.as_tensor(rng.standard_normal((N, d)), dtype=DT).requires_grad_()
    ls = torch.as_tensor(0.3 * rng.standard_normal((N, d)), dtype=DT).requires_grad_()
    mq = torch.as_tensor(rng.standard_normal((N, d)), dtype=DT)
    lq = torch.as_tensor(0.3 * rng.standard_normal((N, d)), dtype=DT)
    C = gaussian_cross_entropy_center(mu, ls, mq, lq).sum()
    gmu, gls = torch.autograd.grad(C, (mu, ls))
    s2 = (2 * ls).exp().detach()
    emu = (mq - mu.detach()) / s2                                # E_q[(u - mu)/sigma^2]
    els = ((2 * lq).exp() + (mq - mu.detach()) ** 2) / s2 - 1.0  # E_q[(u - mu)^2/sigma^2 - 1]
    return {"case": "gaussian analytic m_1 = E_q[z]", "max_abs_err": float(max((gmu - emu).abs().max(),
                                                                               (gls - els).abs().max()))}


def gaussian_state_level(cap, N=8, d=3, K=16, R=20000, M=2 ** 23, B=16, seed=11):
    """Per-state check in the 2Nd sufficient coordinates (d/dmu_t, d/dlog_std_t) of the centre, using the
    estimator the trainer calls (estimators.gaussian_actor_terms, 'tis', cv mode, K aux draws) vs direct MC of
    E_q[min(p/q, c) z].  Rows are independent, so R replicate K-draws are tiled as R*N rows."""
    from sc_rl.estimators import gaussian_actor_terms
    rng = np.random.default_rng(seed)
    mu = rng.standard_normal((N, d)) * 0.5
    ls = np.full((N, d), -0.5) + 0.2 * rng.standard_normal((N, d))
    mu_q = mu + 0.6 * rng.standard_normal((N, d)) * np.exp(ls)
    ls_q = ls + 0.3 * rng.standard_normal((N, d))
    u = mu_q + np.exp(ls_q) * rng.standard_normal((N, d))
    T = lambda x: torch.as_tensor(np.tile(x, (R, 1)), dtype=DT)  # noqa: E731
    mu_t, ls_t = T(mu).requires_grad_(), T(ls).requires_grad_()
    aux = torch.as_tensor(np.random.default_rng(seed + 1).standard_normal((R * N, K, d)), dtype=DT)
    terms = gaussian_actor_terms(mu_t, ls_t, T(mu_q), T(ls_q), T(u), "tis", True, cap, aux)
    gmu, gls = torch.autograd.grad(terms.correction.sum(), (mu_t, ls_t))
    est = torch.cat([gmu, gls], 1).reshape(R, N, 2 * d).numpy()
    e_mean, e_se = est.mean(0), est.std(0, ddof=1) / np.sqrt(R)
    gen = np.random.default_rng(seed + 2)
    ref = np.zeros((B, N, 2 * d))
    for b in range(B):
        for t in range(N):
            e = gen.standard_normal((M // B, d))
            uu = mu_q[t] + np.exp(ls_q[t]) * e
            zp = (uu - mu[t]) / np.exp(ls[t])
            lw = (-0.5 * zp ** 2 - ls[t]).sum(1) - (-0.5 * e ** 2 - ls_q[t]).sum(1)
            w = np.minimum(np.exp(lw), cap)
            ref[b, t, :d] = (w[:, None] * zp / np.exp(ls[t])).mean(0)
            ref[b, t, d:] = (w[:, None] * (zp ** 2 - 1.0)).mean(0)
    r_mean, r_se = ref.mean(0), ref.std(0, ddof=1) / np.sqrt(B)
    se = np.sqrt(e_se ** 2 + r_se ** 2)
    z = (e_mean - r_mean) / se
    from scipy import stats
    chi2 = float((z ** 2).sum())
    return {"case": f"gaussian per-state estimator cap={cap} K={K}", "n_coords": z.size, "R": R, "M_ref": M,
            "max_abs_err": float(np.abs(e_mean - r_mean).max()), "max_SE": float(se.max()),
            "max_abs_ref": float(np.abs(r_mean).max()), "max_abs_z": float(np.abs(z).max()),
            "chi2": chi2, "df": z.size, "chi2_p": float(stats.chi2.sf(chi2, z.size))}


if __name__ == "__main__":
    out = []
    for method, cap in (("tis_gae_sc", 1.0), ("tis_gae_sc", 2.0)):
        out.append(categorical_case(method, cap))
        print(json.dumps(out[-1]), flush=True)
    out.append(vtrace_case())
    print(json.dumps(out[-1]), flush=True)
    out.append(gaussian_m1_exact())
    print(json.dumps(out[-1]), flush=True)
    if len(sys.argv) > 1 and sys.argv[1] == "state":
        for cap in (1.0, 2.0):
            print(json.dumps(gaussian_state_level(cap)), flush=True)
        sys.exit(0)
    for cap in (1.0, 2.0):
        out.append(gaussian_case(cap, R=int(sys.argv[1]) if len(sys.argv) > 1 else 20000,
                                  M=int(sys.argv[2]) if len(sys.argv) > 2 else 2 ** 23))
        print(json.dumps(out[-1]), flush=True)
