"""Stage 2: persistence of the SC correction across rounds (configs/next_phase/DESIGN.md section 6, bullet 2).

Question.  SC changes the SC-off actor term A_used w z by -A_used m_w(s) per state.  Its systematic part (the
drift, E_q[A_used | s] m_w(s) summed over a batch) moves the parameters only if it keeps a consistent direction
over consecutive rounds: then it accumulates; if it rotates, it averages out.  The same question is asked of the
SC-off gradient itself, and of the cross term (does the correction of one round point along or against the SC-off
gradient of other rounds?).  Offline, on diagnostic checkpoints; no env steps.

Per checkpoint (sc_rl.followup.diagnose.load_diag; only checkpoints at full age, realized lag == run lag, as
sc_rl.next_phase.drift.checkpoint_age defines it) the per-episode sums are those of
sc_rl.next_phase.drift.episode_split:

    S_e^base = sum_{t in e} A_used,t (w z)_t / N        S_e^corr = sum_{t in e} A_used,t m_w(s_t) / N

(N = transitions in the batch; gradients w.r.t. the pre-update learner's actor parameters).  drift.py returns only
the summaries, so the loop is reimplemented here (episode_parts) and tests/next_phase/test_stage2_persistence.py
checks that, with drift's aux seed, it reproduces drift.split_checkpoint on real pilot checkpoints (the naive_*
fields below).  Kept per checkpoint: the totals T = sum_e S_e (flat vectors), the within-batch statistics, raw =
||T||, the round and env steps.  Gaussian centres use K auxiliary draws from default_rng(aux_seed) for all N
states, as drift does; here aux_seed is derived per checkpoint from (run_id, name) (aux_seed_for), so the Monte
Carlo error of the centre is independent across checkpoints and does not enter the cross-checkpoint products.

Batch advantage normalisation (TIS+GAE runs).  A_used,t = (a_t - mu_B) / (sigma_B + eps) with the batch's own mean
and (population) std, so the S_e are not independent: every episode moves mu_B and sigma_B.  The within-batch
U-statistic on the S_e (drift's sys_sq = ||T||^2 - noise_var, noise_var the naive variance estimate) is then biased
for ||E T||^2: an episode bootstrap of real pilot batches gives E[naive sys_sq] / ||E T||^2 between 0.62 and 1.16
on the review's six checkpoints (all checkpoints: below).
The mu_B term is large because sum_t g_t / N is not zero (E_q[w z | s] = m_w(s) != 0 under truncation; the
correction's g_t = m_w(s_t) never averages to zero).  Fix (delta method): the totals are linearised in the
batch statistics,

    psi_e = S_e - alpha_e G1 - beta_e T,      G1 = sum_t g_t / N,      alpha_e = sum_{t in e} A_used,t / N,
    beta_e = sum_{t in e} [(sigma_B + eps)^2 A_used,t^2 - sigma_B^2] / (2 sigma_B (sigma_B + eps) N)

(alpha_e G1 = -(dT / dmu_B) IF_e(mu_B), beta_e T = -(dT / dsigma_B) IF_e(sigma_B); sum_e alpha_e = sum_e beta_e = 0,
so sum_e psi_e = T exactly), and the U-statistics are taken on the psi_e: sys_sq = ||T||^2 - noise_var with the
delta-method variance noise_var = sum_e ||psi_e - T / E||^2 E / (E - 1).  This is first-order unbiased (the
remaining bias is second order: an O(1/E) relative error of the variance correction).  On synthetic batches with a
strong episode effect E[sys_sq] / ||E T||^2 = 1.13, 1.04, 1.002 at E = 4, 9, 30 against -2.4, -1.2, 0.21 for the
naive statistic.  Every checkpoint carries an episode-bootstrap self-check (coupling_bootstrap, bootstrap_fields):
on the 630 normalised pilot checkpoints E*[U*] / truth* of corr has median 1.004 and 5-95 % range 0.98-1.16
(naive: 0.955, 0.07-1.12), of base 1.005, 0.994-1.08 (naive: 0.988, 0.82-1.055).  The residual sits in small
batches dominated by one episode: 46 of the 630 corr checkpoints are flagged, 28 of them with one episode holding
more than half of the noise (*_infl_max_share; e.g. a 1000-step Lunar episode with 2/3 of it, where the linearised
and the naive statistic both overestimate by ~18 % in the bootstrap).  *_sys_sq_bc subtracts the bootstrap bias (a
sensitivity variant).  N is treated as fixed (the collector stops at >= target transitions, so N is the target
plus at most one episode per slot), as in drift.  V-trace runs use the unnormalised q - V, so there psi_e = S_e.
The main fields base_sys_sq, corr_sys_sq, *_noise_var, base_corr_sys_dot, sys_cos_base_corr and r_corr_over_base
are the linearised ones and all denominators below use them; naive_* are drift's (equal to drift.split_checkpoint),
kept for comparison with drift / G2, which use the naive statistic (frozen; the same bias applies there).

Cross-checkpoint estimator.  For checkpoints i != j of one run (different rounds, so different batches),

    E[<T_i, T_j>] = <c_i, c_j>,        c_i = E[T_i | learner, critic, normaliser, behaviour snapshot at round i],

because the two batches are independent given the parameter path (the normalisation coupling is within a batch,
so it does not touch this product).  Small bias: theta_j (and the critic, normaliser and, if j - L > i, the
behaviour snapshot of round j) depend on batch i through round i's update, so c_j is correlated with the noise
T_i - c_i; the bias E<T_i - c_i, c_j - E c_j> is the response of round j's expected term to one noisy update step
(first order in the step size), not corrected here.  On the pilots base-base rho and AF exceed their bounds in
all three seeds of Lunar c1.Z g05 (rho 1.26, AF 4.8 of 4) although the denominators pass the self-check (median
ratio 1.01): consistent with a positive update-coupling bias of the numerator at short gaps (not verified), so a
persistence near or above 1 reads as "high", not as a precise value.  The persistence

    rho_ij = <T_i, T_j> / sqrt(sys_sq_i sys_sq_j)

estimates cos(c_i, c_j) as a ratio of an unbiased numerator and (first-order) unbiased denominators; a ratio
estimator is not unbiased itself, |cos| <= 1 holds only for the true value, and the estimate leaves [-1, 1] when the
systematic parts are small relative to the noise (flagged: rho_out_of_range).  It is undefined (NaN, flagged) when a
sys_sq <= 0.  It is computed for corr-corr, base-base, and the cross corr_i-base_j (both orientations: corr of the
earlier checkpoint with base of the later, "corr_base_fwd", and the reverse, "corr_base_bwd"; "corr_base" pools
both), normalised by sqrt(sys_sq_corr_i sys_sq_base_j).  Sign convention: corr is what SC subtracts, so SC's change
is -corr; corr_base > 0 means SC removes a component along the SC-off gradient of the other round (SC works against
it), < 0 means SC adds along it.

Pooling (per cell = run id without block and seed, e.g. lunar.tis_gae.L16.c1.N; per pair type and family/bin):

    rho_pooled = sum_{seeds, pairs} <T_i, T_j> / sqrt(sum sys_sq_i * sum sys_sq_j)

with per-seed values and a seed bootstrap (seeds resampled with replacement; with the 3 pilot seeds this is the
exact distribution over all 3^3 resamples and is labelled as based on 3 seeds: a coarse indication only).  A ratio
of sums is dominated by the seed / group with the largest sys_sq: den_share_by_seed (and, for within:dense, which
pools the dense groups, den_share_by_group) show the weights; read within:<group> next to within:dense.

Per checkpoint r = ssqrt(sys_sq_corr) / sqrt(sys_sq_base) (ssqrt = signed sqrt) gives the relative systematic
size.  Over a group of k checkpoints the accumulation factor

    AF = ||sum_i c_i||^2 / sum_i ||c_i||^2  estimated as  (sum_i sys_sq_i + sum_{i != j} <T_i, T_j>) / sum_i sys_sq_i

satisfies 0 <= AF <= k for the true value (Cauchy-Schwarz: ||sum_i c_i||^2 <= k sum_i ||c_i||^2); it is k if the
directions persist exactly and the sizes are equal, about 1 if they rotate (orthogonal), < 1 if they alternate.
Estimates outside [0, k] are noise-dominated and flagged (af_out_of_bounds, n_seed_out_of_bounds).  r_accum =
ssqrt(acc_corr / acc_base) (acc = the numerator) is the size of the accumulated drift relative to the accumulated
SC-off gradient over the group, combining size and persistence.  The pilot's dense checkpoints (diag_050..053,
diag_090..093) are 1-5 rounds apart, not strictly consecutive rounds, so AF measures accumulation over the span the
group covers; the round gaps are reported.  summary_table formats the per-cell numbers (per-group rho, AF with its
seed-bootstrap interval, flags).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from ...followup import diagnose as D
from ...followup.config import followup_code_hash
from .. import drift as DR

DTYPE = torch.float64
SALT = "sc_rl.next_phase.stage2.persistence"
SCHEMA = 2   # 2: normalisation-coupling linearisation (main sys_sq fields), naive_* = drift's
DEFAULT_GROUPS = {"g05": ("diag_050", "diag_051", "diag_052", "diag_053"),
                  "g09": ("diag_090", "diag_091", "diag_092", "diag_093")}
DEFAULT_SEQUENCE = tuple(f"diag_{10 * k:03d}" for k in range(1, 10))
PAIR_TYPES = ("corr", "base", "corr_base", "corr_base_fwd", "corr_base_bwd")
SCALARS = ("raw", "sys_sq", "sys_signed", "noise_var")


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------


def ssqrt(x: float) -> float:
    """Signed square root (NaN stays NaN)."""
    return math.copysign(math.sqrt(abs(x)), x) if math.isfinite(x) else float("nan")


def aux_seed_for(run_id: str, name: str) -> int:
    """Deterministic per-checkpoint auxiliary seed (< 2^63) from (run_id, name), different for every checkpoint."""
    h = hashlib.sha256(f"{SALT}|{run_id}|{name}".encode()).digest()
    return int.from_bytes(h[:8], "little") >> 1


def cell_of(run_id: str) -> str:
    """fu.<block>.<task>.<algo>....s<seed> -> <task>.<algo>... (block and seed dropped)."""
    p = run_id.split(".")
    if len(p) < 4 or not p[-1].startswith("s"):
        raise ValueError(f"unexpected run id {run_id!r}")
    return ".".join(p[2:-1])


def _ratio(num: float, a: float, b: float) -> float:
    """num / sqrt(a b), NaN unless a > 0 and b > 0."""
    return float(num / math.sqrt(a * b)) if a > 0 and b > 0 and math.isfinite(num) else float("nan")


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(a @ b) / (na * nb) if na > 0 and nb > 0 else float("nan")


def json_clean(x):
    """NaN / inf -> None and numpy scalars -> Python, recursively (strict JSON)."""
    if isinstance(x, dict):
        return {str(k): json_clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ----------------------------------------------------------------------------
# per checkpoint
# ----------------------------------------------------------------------------


def _episode_index(rows):
    _, inv = np.unique(np.asarray(rows), return_inverse=True)
    return inv


def normalisation_weights(A_used, rows, adv_stats, eps: float):
    """Per-episode (alpha, beta) of the batch advantage normalisation A_used = (a - mu_B) / (sigma_B + eps), in
    np.unique(rows) order (module docstring): alpha_e = sum_{t in e} A_used,t / N and
    beta_e = sum_{t in e} [(sigma_B + eps)^2 A_used,t^2 - sigma_B^2] / (2 sigma_B (sigma_B + eps) N).
    None when there is no normalisation (adv_stats None: V-trace) or sigma_B <= 0."""
    if adv_stats is None:
        return None
    s = float(adv_stats[1])
    if not s > 0:
        return None
    eps = float(eps)
    A = np.asarray(A_used, dtype=float)
    N = A.shape[0]
    inv = _episode_index(rows)
    alpha = np.bincount(inv, weights=A) / N
    beta = np.bincount(inv, weights=(s + eps) ** 2 * A * A - s * s) / (2.0 * s * (s + eps) * N)
    return alpha, beta


def linearise(S: torch.Tensor, G1: torch.Tensor, alpha, beta) -> torch.Tensor:
    """psi_e = S_e - alpha_e G1 - beta_e T (T = sum_e S_e): per-episode vectors with the influence of each episode
    on (mu_B, sigma_B) moved into its own term; sum_e psi_e = T (sum alpha = sum beta = 0)."""
    al = torch.as_tensor(np.asarray(alpha, dtype=float), dtype=S.dtype)[:, None]
    be = torch.as_tensor(np.asarray(beta, dtype=float), dtype=S.dtype)[:, None]
    return S - al * G1[None, :] - be * S.sum(0)[None, :]


def episode_parts(d: dict, cap: float | None = None, K: int = 1024, seed: int = 5) -> dict:
    """Per-episode sums [E, P] of the SC-off actor term ("Sb") and of the correction ("Sc") on a loaded diag
    checkpoint, exactly as drift.episode_split builds them (same cap default, same aux draws default_rng(seed) for
    all N states, sliced per episode, same episode order), plus the normalisation coupling: "coupling" = None (no
    advantage normalisation) or {"G1b", "G1c": sum_t g_t / N of each term ([P]), "alpha", "beta": [E],
    "Yb", "Yc": the per-episode sum_{t in e} g_t / N ([E, P]), "SA", "SA2", "n": per-episode sum A_used,
    sum A_used^2, length, "sigma", "eps"}; "info"."""
    actor, X, b = d["actor"], d["X"], d["batch"]
    cap = float(d["cap"] if cap is None else cap)
    A = torch.as_tensor(d["A_used"], dtype=DTYPE)
    N = X.shape[0]
    aux = None
    if actor.kind == "gaussian":
        aux = torch.as_tensor(np.random.default_rng(seed).standard_normal((N, int(K), actor.act_dim)))
    params = list(actor.parameters())
    rows = np.asarray(b["episode_row"])
    keys = [k for k in ("logq", "action", "mu_q", "log_std_q", "latent") if k in b]
    eps = float(d["cfg"].get("adv_norm_eps", 0.0))
    w = normalisation_weights(d["A_used"], rows, d.get("adv_stats"), eps)
    Sb, Sc, Yb, Yc = [], [], [], []
    for e in np.unique(rows):
        idx = np.nonzero(rows == e)[0]
        terms, _ = D._terms(actor, X[idx], {k: b[k][idx] for k in keys}, cap, None if aux is None else aux[idx])
        Ae = A[idx]
        Sb.append(D._flat_grad((Ae * terms.main).sum() / N, params))
        Sc.append(D._flat_grad((Ae * terms.correction).sum() / N, params))
        if w is not None:
            Yb.append(D._flat_grad(terms.main.sum() / N, params))
            Yc.append(D._flat_grad(terms.correction.sum() / N, params))
    info = {"episodes": len(Sb), "n": int(N), "cap": cap, "centre_k": int(K) if aux is not None else None,
            "n_params": int(sum(p.numel() for p in params)),
            "norm_coupling": "linearised (mu_B, sigma_B)" if w is not None else "none (no advantage normalisation)"}
    coupling = None
    if w is not None:
        Yb, Yc = torch.stack(Yb), torch.stack(Yc)
        inv = _episode_index(rows)
        Au = np.asarray(d["A_used"], dtype=float)
        coupling = {"G1b": Yb.sum(0), "G1c": Yc.sum(0), "alpha": w[0], "beta": w[1], "Yb": Yb, "Yc": Yc,
                    "SA": np.bincount(inv, weights=Au), "SA2": np.bincount(inv, weights=Au * Au),
                    "n": np.bincount(inv).astype(float), "sigma": float(d["adv_stats"][1]), "eps": eps}
    return {"Sb": torch.stack(Sb), "Sc": torch.stack(Sc), "coupling": coupling, "info": info}


def episode_vectors(d: dict, cap: float | None = None, K: int = 1024, seed: int = 5):
    """(Sb, Sc, info) of episode_parts (the naive per-episode vectors, drift's)."""
    p = episode_parts(d, cap, K, seed)
    return p["Sb"], p["Sc"], p["info"]


def influence_concentration(S: torch.Tensor, coupling: dict | None, tag: str) -> dict:
    """Share of the largest episode in the (linearised) noise sum_e ||psi_e - T/E||^2 and the effective episode
    count 1 / sum share^2: the delta method and the U-statistic are only first-order safe when no episode dominates
    (e.g. one 1000-step Lunar episode holding 2/3 of the correction's noise; the bootstrap check then shows a
    residual bias)."""
    P = S if coupling is None else linearise(S, coupling[f"G1{tag[0]}"], coupling["alpha"], coupling["beta"])
    dev = P - P.mean(0, keepdim=True)
    q = (dev * dev).sum(1).numpy()
    tot = float(q.sum())
    if not tot > 0:
        return {f"{tag}_infl_max_share": float("nan"), f"{tag}_episodes_eff": float("nan")}
    sh = q / tot
    return {f"{tag}_infl_max_share": float(sh.max()), f"{tag}_episodes_eff": float(1.0 / (sh * sh).sum())}


def coupling_bootstrap(bases: dict, SA, SA2, n, sigma: float, eps: float, R: int = 2000, seed=0) -> dict:
    """Episode bootstrap of one normalised batch (the review check, on every checkpoint): E episodes drawn i.i.d.
    with replacement, the advantage re-normalised with the resample's own mean and population std (N in the 1/N of
    T fixed at the real batch's), and, per tag, E*[U*] of the linearised and of the naive statistic against the
    bootstrap world's ||E* T*||^2 (unbiased: <mean T* over the first R/2 resamples, mean over the rest>).

    bases {tag: (X [E, P], Y [E, P])} with X_e = S_e (A_used-weighted, / N) and Y_e = sum_{t in e} g_t / N; SA, SA2,
    n per-episode sum A_used, sum A_used^2 and length.  Every vector of a resample is a combination of the 2E basis
    vectors (A*_t = k A_t + c), so each resample costs O(E^2) given the Gram matrix of [X; Y].  Returns per tag
    ratio = E*[U*] / truth (and ratio_naive), bias = E*[U*] - truth, its Monte Carlo se, and the counts."""
    SA, SA2, n = (np.asarray(x, dtype=float) for x in (SA, SA2, n))
    E = SA.shape[0]
    se_ = float(sigma) + float(eps)
    rng = np.random.default_rng(seed)
    C = np.stack([np.bincount(rng.integers(0, E, E), minlength=E) for _ in range(int(R))]).astype(float)  # [R, E]
    Ns = C @ n
    Abar = (C @ SA) / Ns
    var = np.maximum((C @ SA2) / Ns - Abar ** 2, 0.0)
    ss = se_ * np.sqrt(var)                                   # resample sigma*
    ok = ss > 0
    k = se_ / (ss + eps)
    c = -se_ * Abar / (ss + eps)
    SAs = k[:, None] * SA[None, :] + c[:, None] * n[None, :]
    SA2s = (k ** 2)[:, None] * SA2[None, :] + (2 * k * c)[:, None] * SA[None, :] + (c ** 2)[:, None] * n[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        al = SAs / Ns[:, None]
        be = ((ss + eps) ** 2)[:, None] * SA2s - (ss ** 2)[:, None] * n[None, :]
        be = be / (2.0 * ss * (ss + eps) * Ns)[:, None]
    tco = np.concatenate([k[:, None] * C, c[:, None] * C], 1)                 # T* coefficients [R, 2E]
    hco = np.concatenate([np.zeros_like(C), C], 1)                            # G1* coefficients
    out = {"resamples": int(R), "n_bad": int((~ok).sum()), "E": int(E),
           "method": "episode bootstrap, advantage re-normalised per resample, N fixed"}
    half = int(R) // 2
    for tag, (X, Y) in bases.items():
        B = np.concatenate([np.asarray(X, dtype=float), np.asarray(Y, dtype=float)], 0)        # [2E, P]
        G = B @ B.T
        dXX, dYY, dXY = np.diag(G)[:E], np.diag(G)[E:], np.diag(G[:E, E:])
        Gt, Gh = tco @ G, hco @ G
        tGt, hGh, hGt = (tco * Gt).sum(1), (hco * Gh).sum(1), (hco * Gt).sum(1)
        sq_naive = (k ** 2)[:, None] * dXX + (c ** 2)[:, None] * dYY + (2 * k * c)[:, None] * dXY      # ||S*_e||^2
        sq_lin = (sq_naive + al ** 2 * hGh[:, None] + be ** 2 * tGt[:, None] + 2 * al * be * hGt[:, None]
                  - 2 * al * (k[:, None] * Gh[:, :E] + c[:, None] * Gh[:, E:])
                  - 2 * be * (k[:, None] * Gt[:, :E] + c[:, None] * Gt[:, E:]))
        f = E / (E - 1.0)
        u_lin = (tGt - (C * sq_lin).sum(1)) * f
        u_nai = (tGt - (C * sq_naive).sum(1)) * f
        a_, b_ = tco[:half][ok[:half]].mean(0), tco[half:][ok[half:]].mean(0)
        truth = float(a_ @ G @ b_)
        ul, un = u_lin[ok], u_nai[ok]
        mse = float(ul.std(ddof=1) / math.sqrt(len(ul))) if len(ul) > 1 else float("nan")
        z = Gt[ok] @ tco[ok].mean(0)                 # first-order Monte Carlo error of the half-split truth
        tse = float(math.sqrt(2.0 * z.var(ddof=1) / max(half, 1))) if len(z) > 1 else float("nan")
        out[tag] = {"truth": truth, "mean_u": float(ul.mean()), "mean_u_naive": float(un.mean()),
                    "bias": float(ul.mean() - truth), "bias_naive": float(un.mean() - truth), "mc_se_mean_u": mse,
                    "mc_se_truth": tse, "mc_se_bias": float(math.hypot(mse, tse)),
                    "ratio": float(ul.mean() / truth) if truth != 0 else float("nan"),
                    "ratio_naive": float(un.mean() / truth) if truth != 0 else float("nan")}
    return out


NAIVE_KEYS = ("base_sys_sq", "base_sys_signed", "base_noise_var", "corr_sys_sq", "corr_sys_signed", "corr_noise_var",
              "base_corr_sys_dot", "sys_cos_base_corr")


def _within(Sb: torch.Tensor, Sc: torch.Tensor) -> dict:
    out = {}
    for tag, S in (("base", Sb), ("corr", Sc)):
        for k, v in DR.u_split(S).items():
            out[f"{tag}_{k}"] = v
    out["base_corr_sys_dot"] = DR.u_cross(Sb, Sc)
    out["sys_cos_base_corr"] = _ratio(out["base_corr_sys_dot"], out["base_sys_sq"], out["corr_sys_sq"])
    return out


def checkpoint_stats(Sb: torch.Tensor, Sc: torch.Tensor, coupling: dict | None = None) -> dict:
    """Within-batch summaries (drift.u_split / u_cross, E >= 2) plus r = ssqrt(corr_sys_sq) / sqrt(base_sys_sq).
    With `coupling` (episode_parts) the main fields are computed on the linearised psi_e (module docstring) and
    naive_* hold drift's statistics on the S_e; without it (no normalisation) both are the same."""
    naive = _within(Sb, Sc)
    if coupling is None:
        out = dict(naive)
    else:
        out = _within(linearise(Sb, coupling["G1b"], coupling["alpha"], coupling["beta"]),
                      linearise(Sc, coupling["G1c"], coupling["alpha"], coupling["beta"]))
    for k in NAIVE_KEYS:
        out[f"naive_{k}"] = naive[k]
    out["linearised"] = coupling is not None
    for tag, S in (("base", Sb), ("corr", Sc)):
        out.update(influence_concentration(S, coupling, tag))
    out["r_corr_over_base"] = (ssqrt(out["corr_sys_sq"]) / math.sqrt(out["base_sys_sq"])
                               if out["base_sys_sq"] > 0 else float("nan"))
    out["base_sys_nonpos"] = bool(out["base_sys_sq"] <= 0)
    out["corr_sys_nonpos"] = bool(out["corr_sys_sq"] <= 0)
    out["naive_base_sys_nonpos"] = bool(out["naive_base_sys_sq"] <= 0)
    out["naive_corr_sys_nonpos"] = bool(out["naive_corr_sys_sq"] <= 0)
    return out


BOOT_FLAG_REL = 0.10


def bootstrap_fields(parts: dict, row: dict, R: int, seed) -> dict:
    """Per-checkpoint self-check of the within-batch statistic (coupling_bootstrap) and the bootstrap
    bias-corrected sys_sq_bc = sys_sq - (E*[U*] - truth*) (a sensitivity variant; the main fields stay the
    linearised ones).  Without normalisation the statistic is linear in the episodes, U is unbiased, and
    sys_sq_bc = sys_sq.  {tag}_boot_flag: |ratio - 1| > 0.10 and |bias| > 2 Monte Carlo se."""
    out: dict = {}
    cp = parts["coupling"]
    if cp is None or not R:
        for tag in ("base", "corr"):
            out[f"{tag}_sys_sq_bc"] = row[f"{tag}_sys_sq"]
            out.update({f"{tag}_boot_{k}": float("nan") for k in ("ratio", "ratio_naive", "bias", "bias_se")})
            out[f"{tag}_boot_flag"] = False
        out["boot"] = "none (no advantage normalisation: U unbiased)" if cp is None else "off"
        return out
    bt = coupling_bootstrap({"base": (parts["Sb"].numpy(), cp["Yb"].numpy()),
                             "corr": (parts["Sc"].numpy(), cp["Yc"].numpy())},
                            cp["SA"], cp["SA2"], cp["n"], cp["sigma"], cp["eps"], R, seed)
    for tag in ("base", "corr"):
        b = bt[tag]
        out[f"{tag}_boot_ratio"], out[f"{tag}_boot_ratio_naive"] = b["ratio"], b["ratio_naive"]
        out[f"{tag}_boot_bias"], out[f"{tag}_boot_bias_se"] = b["bias"], b["mc_se_bias"]
        out[f"{tag}_boot_bias_naive"] = b["bias_naive"]
        out[f"{tag}_sys_sq_bc"] = row[f"{tag}_sys_sq"] - b["bias"]
        out[f"{tag}_boot_flag"] = bool(abs(b["ratio"] - 1.0) > BOOT_FLAG_REL and abs(b["bias"]) > 2 * b["mc_se_bias"])
    out["boot"] = f"{bt['method']}; {bt['resamples']} resamples ({bt['n_bad']} degenerate)"
    out["boot_resamples"], out["boot_n_bad"] = bt["resamples"], bt["n_bad"]
    return out


def _file_sig(p: Path) -> list:
    s = p.stat()
    return [int(s.st_size), int(s.st_mtime_ns)]


def cache_path(cache_dir: str | Path, run_id: str, name: str) -> Path:
    return Path(cache_dir) / run_id / f"{name}.npz"


def _settings_key(run_dir: Path, name: str, K: int, aux_seed: int, lag: int | None, boot: int = 0) -> dict:
    return {"schema": SCHEMA, "run_id": run_dir.name, "name": name, "K": int(K), "aux_seed": int(aux_seed),
            "lag": None if lag is None else int(lag), "boot": int(boot), "followup_code_hash": followup_code_hash(),
            "ckpt_sig": _file_sig(run_dir / "checkpoints" / f"{name}.pt"),
            "batch_sig": _file_sig(run_dir / "diag" / f"{name}_batch.npz")}


def read_cache(path: Path) -> tuple[dict, np.ndarray, np.ndarray] | None:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        return meta, np.array(z["T_base"]), np.array(z["T_corr"])


def checkpoint_record(run_dir: str, name: str, lag: int | None, K: int = 1024, aux_seed: int | None = None,
                      cache_dir: str | None = None, require_full_age: bool = True,
                      return_vectors: bool = False, boot: int = 2000) -> dict:
    """Pool worker: one checkpoint's totals and within-batch statistics.

    aux_seed None -> aux_seed_for(run_id, name).  boot: episode-bootstrap resamples of the self-check
    (bootstrap_fields; 0 = off; drawn from default_rng([aux_seed, 1])).  With cache_dir the totals T_base, T_corr
    and the scalar row are written to <cache_dir>/<run_id>/<name>.npz (reused when K, aux seed, lag, boot,
    training-code hash and the input files' size/mtime match).  Returns the scalar row (with "cache" = path) or a
    row with "skip" (missing / not_full_age / fewer than 2 episodes / error); return_vectors adds the totals as
    numpy arrays."""
    run_dir = Path(run_dir)
    seed = aux_seed_for(run_dir.name, name) if aux_seed is None else int(aux_seed)
    meta = {"run_id": run_dir.name, "name": name, "fraction": DR.fraction_of(name), "aux_seed": seed, "K": int(K)}
    try:
        cp = None
        if cache_dir is not None:
            cp = cache_path(cache_dir, run_dir.name, name)
            if (run_dir / "checkpoints" / f"{name}.pt").exists() and (run_dir / "diag" / f"{name}_batch.npz").exists():
                key = _settings_key(run_dir, name, K, seed, lag, boot)
                hit = read_cache(cp)
                if hit is not None and hit[0].get("key") == key:
                    row = {**hit[0]["row"], "cache": str(cp), "cache_hit": True}
                    if require_full_age and not row.get("full_age", False):
                        return {**meta, **{k: row[k] for k in ("round", "behavior_version", "realized_lag",
                                                                 "env_steps", "full_age") if k in row},
                                "skip": "not_full_age"}
                    if return_vectors:
                        row["T_base"], row["T_corr"] = hit[1], hit[2]
                    return row
        age = DR.checkpoint_age(run_dir, name)
        if age is None:
            return {**meta, "skip": "missing"}
        meta.update(age)
        meta["full_age"] = lag is None or age["realized_lag"] == int(lag)
        if require_full_age and not meta["full_age"]:
            return {**meta, "skip": "not_full_age"}
        d = D.load_diag(run_dir, name)
        if d is None:
            return {**meta, "skip": "missing"}
        meta.update({"algo": d["cfg"]["algo"], "baseline": d["cfg"].get("baseline", "critic"),
                     "sc": bool(d["cfg"].get("sc", False)), "lag": None if lag is None else int(lag)})
        parts = episode_parts(d, None, K, seed)
        Sb, Sc = parts["Sb"], parts["Sc"]
        meta.update(parts["info"])
        if Sb.shape[0] < 2:
            return {**meta, "skip": "fewer than 2 episodes"}
        row = {**meta, **checkpoint_stats(Sb, Sc, parts["coupling"])}
        row.update(bootstrap_fields(parts, row, int(boot), [int(seed), 1]))
        Tb, Tc = Sb.sum(0).numpy(), Sc.sum(0).numpy()
        if cp is not None:
            cp.parent.mkdir(parents=True, exist_ok=True)
            tmp = cp.with_name(cp.name + f".tmp{os.getpid()}.npz")
            key = _settings_key(run_dir, name, K, seed, lag, boot)
            np.savez_compressed(tmp, T_base=Tb, T_corr=Tc, meta=np.array(json.dumps({"key": key, "row": row})))
            os.replace(tmp, cp)
            row = {**row, "cache": str(cp), "cache_hit": False}
        if return_vectors:
            row["T_base"], row["T_corr"] = Tb, Tc
        return row
    except Exception as e:  # noqa: BLE001 -- recorded and counted
        return {**meta, "skip": f"error: {e!r}"}


# ----------------------------------------------------------------------------
# pairs
# ----------------------------------------------------------------------------


def pair_stats(a: dict, b: dict) -> dict:
    """Cross-checkpoint products of two records of one run (a: the earlier round), each with T_base, T_corr and
    base_sys_sq, corr_sys_sq.  dot_* are unbiased (up to the update-coupling bias, module docstring) for the inner
    products of the expected totals; rho_* the normalised persistence (NaN + flag when a sys_sq <= 0); cos_* the
    plain cosines of the totals (biased toward 0 by the noise, for reference)."""
    out = {"dot_corr": float(a["T_corr"] @ b["T_corr"]), "dot_base": float(a["T_base"] @ b["T_base"]),
           "dot_corr_base_fwd": float(a["T_corr"] @ b["T_base"]), "dot_corr_base_bwd": float(b["T_corr"] @ a["T_base"])}
    out["rho_corr"] = _ratio(out["dot_corr"], a["corr_sys_sq"], b["corr_sys_sq"])
    out["rho_base"] = _ratio(out["dot_base"], a["base_sys_sq"], b["base_sys_sq"])
    out["rho_corr_base_fwd"] = _ratio(out["dot_corr_base_fwd"], a["corr_sys_sq"], b["base_sys_sq"])
    out["rho_corr_base_bwd"] = _ratio(out["dot_corr_base_bwd"], b["corr_sys_sq"], a["base_sys_sq"])
    out["flag_sys_nonpos"] = bool(min(a["corr_sys_sq"], b["corr_sys_sq"], a["base_sys_sq"], b["base_sys_sq"]) <= 0)
    out["cos_corr"] = _cos(a["T_corr"], b["T_corr"])
    out["cos_base"] = _cos(a["T_base"], b["T_base"])
    return out


def pair_items(p: dict, a: dict, b: dict, ptype: str) -> list[tuple[float, float, float]]:
    """(dot, den_a, den_b) items of one pair for pooling a pair type ("corr_base" gives both orientations)."""
    if ptype == "corr":
        return [(p["dot_corr"], a["corr_sys_sq"], b["corr_sys_sq"])]
    if ptype == "base":
        return [(p["dot_base"], a["base_sys_sq"], b["base_sys_sq"])]
    fwd = (p["dot_corr_base_fwd"], a["corr_sys_sq"], b["base_sys_sq"])
    bwd = (p["dot_corr_base_bwd"], b["corr_sys_sq"], a["base_sys_sq"])
    return {"corr_base_fwd": [fwd], "corr_base_bwd": [bwd], "corr_base": [fwd, bwd]}[ptype]


def families_of(names: tuple[str, str], groups: dict, sequence: tuple) -> list[tuple[str, str]]:
    """(family, bin) memberships of a checkpoint pair (in the order the run's rounds give)."""
    out = []
    x, y = names
    for g, members in groups.items():
        if x in members and y in members:
            k = abs(members.index(y) - members.index(x))
            out += [(f"within:{g}", str(k)), (f"within:{g}", "all")]
            if len(groups) > 1:
                out += [("within:dense", str(k)), ("within:dense", "all")]
    gl = list(groups)
    for g, h in itertools.combinations(gl, 2):
        if (x in groups[g] and y in groups[h]) or (x in groups[h] and y in groups[g]):
            out.append((f"cross:{g}-{h}", "all"))
    if x in sequence and y in sequence:
        k = abs(sequence.index(y) - sequence.index(x))
        out += [("seq", str(k)), ("seq", "all")]
    return out


def run_pairs(recs: list[dict], groups: dict, sequence: tuple) -> list[dict]:
    """All pairs (a earlier than b) of one run's usable records whose names share a family."""
    recs = sorted(recs, key=lambda r: r["round"])
    out = []
    for a, b in itertools.combinations(recs, 2):
        fam = families_of((a["name"], b["name"]), groups, sequence)
        if not fam:
            continue
        if a["round"] == b["round"]:
            raise ValueError(f"{a['run_id']}: {a['name']} and {b['name']} share round {a['round']}")
        out.append({"run_id": a["run_id"], "cell": a["cell"], "seed": a["seed"], "a": a["name"], "b": b["name"],
                    "round_a": a["round"], "round_b": b["round"], "gap_rounds": b["round"] - a["round"],
                    "env_steps_a": a["env_steps"], "env_steps_b": b["env_steps"],
                    "families": [list(f) for f in fam], **pair_stats(a, b)})
    return out


# ----------------------------------------------------------------------------
# pooling over seeds
# ----------------------------------------------------------------------------


def seed_bootstrap(per_seed: np.ndarray, stat, n_boot: int = 10000, seed: int = 0, exact_max: int = 50000) -> dict:
    """Seed bootstrap of stat(sum over resampled seeds of the additive rows per_seed [n_seeds, m]).  Exact
    enumeration of all n^n ordered resamples when n^n <= exact_max (3 seeds: 27), else n_boot draws from
    default_rng(seed).  Returns the 5 / 50 / 95 % quantiles (q05, q50, q95) only when every resample is finite;
    if some are NaN (a resampled denominator <= 0), the quantiles of the finite ones are under "finite_only" and
    should not be read as an interval."""
    per_seed = np.asarray(per_seed, dtype=float)
    n = per_seed.shape[0]
    if n == 0:
        return {"n_seeds": 0}
    if n ** n <= exact_max:
        idx = np.array(list(itertools.product(range(n), repeat=n)))
        method = f"exact enumeration of all {n}^{n} resamples"
    else:
        idx = np.random.default_rng(seed).integers(0, n, size=(int(n_boot), n))
        method = f"{int(n_boot)} resamples, default_rng({seed})"
    vals = np.array([stat(per_seed[i].sum(0)) for i in idx], dtype=float)
    fin = vals[np.isfinite(vals)]
    out = {"n_seeds": n, "method": method, "resamples": int(len(vals)), "n_nan": int(len(vals) - len(fin)),
           "label": f"seed bootstrap over {n} seeds" + (" (3 pilot seeds: coarse indication only)" if n <= 3 else "")}
    if len(fin):
        q = {"q05": float(np.quantile(fin, 0.05)), "q50": float(np.quantile(fin, 0.5)),
             "q95": float(np.quantile(fin, 0.95))}
        if len(fin) == len(vals):
            out.update(q)
        else:
            out["finite_only"] = q
    return out


def _rho_stat(v: np.ndarray) -> float:
    return _ratio(v[0], v[1], v[2])


def pool_items(items_by_seed: dict, n_boot: int = 10000) -> dict:
    """items_by_seed {seed: [(dot, den_a, den_b), ...]} -> pooled rho = sum dot / sqrt(sum den_a sum den_b), per-seed
    rho, mean of the per-item rho (finite ones), the seed bootstrap of the pooled rho, flags (rho_out_of_range:
    |pooled rho| > 1, impossible for the true cosine; n_seed_out_of_range, n_seed_undefined) and each seed's share
    of the summed denominators (den_share_by_seed, max_den_share: a ratio of sums follows the dominant seed)."""
    seeds = sorted(items_by_seed)
    sums = np.array([np.sum(np.array(items_by_seed[s], dtype=float).reshape(-1, 3), 0) for s in seeds]).reshape(-1, 3)
    tot = sums.sum(0)
    per_item = [_ratio(*it) for s in seeds for it in items_by_seed[s]]
    fin = [x for x in per_item if math.isfinite(x)]
    rho = _rho_stat(tot)
    per_seed = {str(s): _rho_stat(v) for s, v in zip(seeds, sums)}
    dsum = sums[:, 1] + sums[:, 2]
    share = {str(s): (float(x / dsum.sum()) if dsum.sum() != 0 else float("nan")) for s, x in zip(seeds, dsum)}
    return {"rho_pooled": rho, "num": float(tot[0]), "den_a": float(tot[1]), "den_b": float(tot[2]),
            "n_items": len(per_item), "n_items_flagged": len(per_item) - len(fin),
            "mean_item_rho": float(np.mean(fin)) if fin else float("nan"),
            "median_item_rho": float(np.median(fin)) if fin else float("nan"),
            "per_seed": per_seed,
            "rho_out_of_range": bool(math.isfinite(rho) and abs(rho) > 1.0),
            "n_seed_out_of_range": int(sum(math.isfinite(v) and abs(v) > 1.0 for v in per_seed.values())),
            "n_seed_undefined": int(sum(not math.isfinite(v) for v in per_seed.values())),
            "den_share_by_seed": share,
            "max_den_share": float(max(share.values())) if share and all(map(math.isfinite, share.values()))
            else float("nan"),
            "bootstrap": seed_bootstrap(sums, _rho_stat, n_boot)}


def accumulation(recs: list[dict], tag: str, dots: dict) -> tuple[float, float]:
    """(numerator, denominator) of the accumulation factor of one run's group: numerator
    sum_i sys_sq_i + sum_{i != j} <T_i, T_j> (unbiased for ||sum_i c_i||^2), denominator sum_i sys_sq_i.
    dots {(name_i, name_j): <T_i, T_j>} over the unordered pairs; recomputed from the vectors if missing."""
    den = float(sum(r[f"{tag}_sys_sq"] for r in recs))
    cross = 0.0
    for a, b in itertools.combinations(recs, 2):
        k = (a["name"], b["name"])
        v = dots.get(k, dots.get(k[::-1]))
        if v is None:
            v = float(a[f"T_{tag}"] @ b[f"T_{tag}"])
        cross += 2.0 * v
    return den + cross, den


def _af_stat(v: np.ndarray) -> float:
    return float(v[0] / v[1]) if v[1] > 0 else float("nan")


def _racc_stat(v: np.ndarray) -> float:
    return ssqrt(v[0] / v[1]) if v[1] > 0 else float("nan")


def group_summary(recs_by_seed: dict, dots_by_seed: dict, n_boot: int = 10000) -> dict:
    """Per (cell, group): accumulation factors (corr, base), r (relative systematic size) and r_accum, the
    same-round systematic corr-base cosine, all pooled over seeds with per-seed values and the seed bootstrap.
    The true AF lies in [0, k] (k = checkpoints in the group); af_out_of_bounds / n_seed_out_of_bounds flag
    estimates outside it (noise-dominated)."""
    seeds = sorted(recs_by_seed)
    out: dict = {"k_by_seed": {str(s): len(recs_by_seed[s]) for s in seeds},
                 "names_by_seed": {str(s): [r["name"] for r in recs_by_seed[s]] for s in seeds}}
    acc = {}
    ks = {s: len(recs_by_seed[s]) for s in seeds}
    kmax = max(ks.values())
    for tag in ("corr", "base"):
        rows = np.array([accumulation(recs_by_seed[s], tag, dots_by_seed[s][tag]) for s in seeds],
                        dtype=float).reshape(-1, 2)
        acc[tag] = rows
        tot = rows.sum(0)
        af = _af_stat(tot)
        per_seed = {str(s): _af_stat(v) for s, v in zip(seeds, rows)}
        out[f"af_{tag}"] = {"af_pooled": af, "num": float(tot[0]), "den": float(tot[1]), "per_seed": per_seed,
                            "k": int(kmax), "bounds": [0, int(kmax)],
                            "af_out_of_bounds": bool(math.isfinite(af) and not (0.0 <= af <= kmax)),
                            "n_seed_out_of_bounds": int(sum(math.isfinite(per_seed[str(s)])
                                                            and not (0.0 <= per_seed[str(s)] <= ks[s]) for s in seeds)),
                            "n_seed_undefined": int(sum(not math.isfinite(v) for v in per_seed.values())),
                            "bootstrap": seed_bootstrap(rows, _af_stat, n_boot)}
    both = np.concatenate([acc["corr"][:, :1], acc["base"][:, :1]], 1)
    out["r_accum"] = {"pooled": _racc_stat(both.sum(0)),
                      "per_seed": {str(s): _racc_stat(v) for s, v in zip(seeds, both)},
                      "bootstrap": seed_bootstrap(both, _racc_stat, n_boot),
                      "definition": "ssqrt(acc_corr / acc_base), acc = sum_i sys_sq_i + sum_{i!=j} <T_i, T_j>"}
    sz = np.array([[sum(r["corr_sys_sq"] for r in recs_by_seed[s]), sum(r["base_sys_sq"] for r in recs_by_seed[s]),
                    sum(r["base_corr_sys_dot"] for r in recs_by_seed[s])] for s in seeds], dtype=float).reshape(-1, 3)
    rc = [r["r_corr_over_base"] for s in seeds for r in recs_by_seed[s] if math.isfinite(r["r_corr_over_base"])]
    out["r"] = {"pooled": _racc_stat(sz.sum(0)[:2]), "per_seed": {str(s): _racc_stat(v[:2]) for s, v in zip(seeds, sz)},
                "median_checkpoint": float(np.median(rc)) if rc else float("nan"),
                "bootstrap": seed_bootstrap(sz[:, :2], _racc_stat, n_boot),
                "definition": "ssqrt(sum corr_sys_sq / sum base_sys_sq)"}
    same = sz[:, [2, 0, 1]]
    rs = _rho_stat(same.sum(0))
    out["corr_base_same_round"] = {"rho_pooled": rs, "rho_out_of_range": bool(math.isfinite(rs) and abs(rs) > 1.0),
                                   "per_seed": {str(s): _rho_stat(v) for s, v in zip(seeds, same)},
                                   "definition": "sum base_corr_sys_dot / sqrt(sum corr_sys_sq sum base_sys_sq)"}
    return out


def summarize(records: list[dict], groups: dict, sequence: tuple, n_boot: int = 10000) -> dict:
    """records: usable per-checkpoint rows (with cell, seed, T_base, T_corr).  Returns {"pairs": [...],
    "cells": {cell: {"pairs": {family: {bin: {ptype: pooled}}}, "groups": {group: group_summary}}}}."""
    by_run: dict = {}
    for r in records:
        by_run.setdefault(r["run_id"], []).append(r)
    pairs, rec_index = [], {}
    for rid, rr in sorted(by_run.items()):
        names = [r["name"] for r in rr]
        if len(set(names)) != len(names):
            raise ValueError(f"{rid}: duplicate checkpoint names")
        for r in rr:
            rec_index[(rid, r["name"])] = r
        pairs += run_pairs(rr, groups, sequence)
    cells: dict = {}
    for cell in sorted({r["cell"] for r in records}):
        cp = [p for p in pairs if p["cell"] == cell]
        fam_bins = sorted({tuple(f) for p in cp for f in p["families"]},
                          key=lambda fb: (fb[0], fb[1] == "all", int(fb[1]) if fb[1] != "all" else 0))
        cpairs: dict = {}
        for fam, bn in fam_bins:
            sel = [p for p in cp if [fam, bn] in p["families"]]
            gaps = [p["gap_rounds"] for p in sel]
            entry = {"n_pairs": len(sel), "gap_rounds_mean": float(np.mean(gaps)), "gap_rounds_min": int(min(gaps)),
                     "gap_rounds_max": int(max(gaps)), "seeds": sorted({p["seed"] for p in sel})}
            for pt in PAIR_TYPES:
                items: dict = {}
                by_group: dict = {}
                for p in sel:
                    a, b = rec_index[(p["run_id"], p["a"])], rec_index[(p["run_id"], p["b"])]
                    it = pair_items(p, a, b, pt)
                    items.setdefault(p["seed"], []).extend(it)
                    if fam == "within:dense":
                        g = next(f[0][len("within:"):] for f in p["families"]
                                 if f[0].startswith("within:") and f[0] != "within:dense")
                        by_group[g] = by_group.get(g, 0.0) + sum(x[1] + x[2] for x in it)
                entry[pt] = pool_items(items, n_boot)
                if by_group:
                    tot = sum(by_group.values())
                    entry[pt]["den_share_by_group"] = {g: (v / tot if tot != 0 else float("nan"))
                                                       for g, v in sorted(by_group.items())}
            cpairs.setdefault(fam, {})[bn] = entry
        cgroups: dict = {}
        for g, members in list(groups.items()) + [("seq", tuple(sequence))]:
            recs_by_seed: dict = {}
            for r in records:
                if r["cell"] == cell and r["name"] in members:
                    recs_by_seed.setdefault(r["seed"], []).append(r)
            recs_by_seed = {s: sorted(v, key=lambda r: r["round"]) for s, v in recs_by_seed.items() if len(v) >= 2}
            if not recs_by_seed:
                continue
            dots_by_seed = {}
            for s, rr in recs_by_seed.items():
                d = {"corr": {}, "base": {}}
                for p in cp:
                    if p["seed"] == s and p["a"] in members and p["b"] in members:
                        d["corr"][(p["a"], p["b"])] = p["dot_corr"]
                        d["base"][(p["a"], p["b"])] = p["dot_base"]
                dots_by_seed[s] = d
            cgroups[g] = group_summary(recs_by_seed, dots_by_seed, n_boot)
        cells[cell] = {"pairs": cpairs, "groups": cgroups}
        if all("naive_corr_sys_sq" in r and "corr_sys_sq_bc" in r for r in records if r["cell"] == cell):
            cells[cell]["quality"] = checkpoint_quality([r for r in records if r["cell"] == cell])
    return {"pairs": pairs, "cells": cells}


# ----------------------------------------------------------------------------
# denominator variants (sensitivity) and checkpoint quality
# ----------------------------------------------------------------------------

VARIANTS = {
    "linearised": "main: within-batch U-statistics on the psi_e (normalisation coupling linearised)",
    "bootstrap_bias_corrected": "sys_sq_bc = linearised sys_sq - its episode-bootstrap bias (corr/base sys_sq only; "
                                "the same-batch corr-base dot stays linearised)",
    "naive": "drift.py's U-statistic on the S_e (biased by the normalisation coupling; reproduces schema 1)",
}


def with_variant(records: list[dict], variant: str) -> list[dict]:
    """Shallow copies of the records whose base_sys_sq / corr_sys_sq (and r, base_corr_sys_dot for naive) are
    those of `variant` (VARIANTS), so summarize gives the same layout for each."""
    if variant == "linearised":
        return records
    out = []
    for r in records:
        x = dict(r)
        if variant == "naive":
            for k in ("base_sys_sq", "corr_sys_sq", "base_corr_sys_dot"):
                x[k] = r[f"naive_{k}"]
        elif variant == "bootstrap_bias_corrected":
            for k in ("base_sys_sq", "corr_sys_sq"):
                x[k] = r[f"{k.split('_')[0]}_sys_sq_bc"]
        else:
            raise ValueError(variant)
        x["r_corr_over_base"] = ssqrt(x["corr_sys_sq"]) / math.sqrt(x["base_sys_sq"]) if x["base_sys_sq"] > 0 \
            else float("nan")
        out.append(x)
    return out


def _q(v: list[float]) -> dict:
    v = [x for x in v if math.isfinite(x)]
    if not v:
        return {"n": 0}
    return {"n": len(v), "median": float(np.median(v)), "min": float(min(v)), "max": float(max(v))}


def checkpoint_quality(records: list[dict]) -> dict:
    """Per cell: how many checkpoints have sys_sq <= 0 (linearised / naive), the episode-bootstrap self-check
    ratios E*[U*] / truth (linearised and naive), flagged checkpoints (|ratio - 1| > 0.10, beyond 2 se) and
    checkpoints where one episode holds more than half of the linearised noise."""
    out: dict = {"n_checkpoints": len(records),
                 "episodes": _q([float(r.get("episodes", float("nan"))) for r in records])}
    for tag in ("corr", "base"):
        out[f"{tag}_sys_nonpos"] = int(sum(r[f"{tag}_sys_sq"] <= 0 for r in records))
        out[f"{tag}_sys_nonpos_naive"] = int(sum(r[f"naive_{tag}_sys_sq"] <= 0 for r in records))
        out[f"{tag}_sys_nonpos_bc"] = int(sum(r[f"{tag}_sys_sq_bc"] <= 0 for r in records))
        out[f"{tag}_boot_ratio"] = _q([r.get(f"{tag}_boot_ratio", float("nan")) for r in records])
        out[f"{tag}_boot_ratio_naive"] = _q([r.get(f"{tag}_boot_ratio_naive", float("nan")) for r in records])
        out[f"{tag}_boot_flagged"] = int(sum(bool(r.get(f"{tag}_boot_flag", False)) for r in records))
        out[f"{tag}_dominant_episode"] = int(sum(r.get(f"{tag}_infl_max_share", 0.0) > 0.5 for r in records))
    return out


# ----------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------


def persistence(targets: list[dict], groups: dict | None = None, sequence: tuple | None = None, K: int = 1024,
                workers: int = 1, cache_dir: str | Path | None = None, n_boot: int = 10000, log=None,
                boot: int = 2000, variants: tuple = ("bootstrap_bias_corrected", "naive")) -> dict:
    """targets: [{run_dir, run_id, cell, seed, lag}].  Every checkpoint named in groups or sequence is split in a
    pool of `workers` single-thread spawn processes (drift.run_pool; cached in cache_dir), then pairs, pooled
    persistence, accumulation factors and r are computed from the cached totals.  boot: per-checkpoint
    episode-bootstrap resamples (bootstrap_fields).  "cells" uses the linearised denominators; "sensitivity"
    repeats the cell summaries with the other denominator variants (VARIANTS).  Offline (no env steps)."""
    groups = dict(DEFAULT_GROUPS if groups is None else groups)
    sequence = tuple(DEFAULT_SEQUENCE if sequence is None else sequence)
    names = sorted({n for m in groups.values() for n in m} | set(sequence))
    jobs, meta = [], []
    for t in targets:
        for name in names:
            jobs.append((str(t["run_dir"]), name, t["lag"], int(K), None, None if cache_dir is None else str(cache_dir),
                         True, cache_dir is None, int(boot)))
            meta.append(t)
    rows = DR.run_pool(checkpoint_record, jobs, workers, log, "persistence checkpoints")
    records = []
    for r, t, j in zip(rows, meta, jobs):
        r.update({"run_id": t["run_id"], "name": j[1], "cell": t["cell"], "seed": int(t["seed"])})
        if "skip" in r:
            continue
        if "T_base" not in r:
            hit = read_cache(Path(r["cache"]))
            r["T_base"], r["T_corr"] = hit[1], hit[2]
        records.append(r)
    out = summarize(records, groups, sequence, n_boot)
    out["sensitivity"] = {}
    for v in variants:
        if v == "bootstrap_bias_corrected" and not boot:
            continue
        out["sensitivity"][v] = {"description": VARIANTS[v],
                                 "cells": summarize(with_variant(records, v), groups, sequence, n_boot)["cells"]}
    skipped: dict = {}
    for r in rows:
        if "skip" in r:
            k = r["skip"] if not r["skip"].startswith("error") else "error"
            skipped[k] = skipped.get(k, 0) + 1
    out["checkpoints"] = [{k: v for k, v in r.items() if k not in ("T_base", "T_corr")} for r in rows]
    out["skipped"] = skipped
    out["settings"] = {"K": int(K), "aux_seed_rule": f"sha256('{SALT}|<run_id>|<name>')[:8] little-endian >> 1",
                       "groups": {g: list(m) for g, m in groups.items()}, "sequence": list(sequence),
                       "names": names, "require_full_age": True, "n_boot": int(n_boot),
                       "bootstrap_quantiles": [0.05, 0.5, 0.95], "pair_types": list(PAIR_TYPES),
                       "schema": SCHEMA, "denominators": VARIANTS["linearised"],
                       "checkpoint_bootstrap_resamples": int(boot), "boot_flag_rel": BOOT_FLAG_REL,
                       "variants": {v: VARIANTS[v] for v in out["sensitivity"]},
                       "followup_code_hash": followup_code_hash(), "env_steps": 0}
    return out


# ----------------------------------------------------------------------------
# summary table (markdown)
# ----------------------------------------------------------------------------


def _fmt(x, d: int = 2, lo=None, hi=None) -> str:
    if x is None or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
        return "nan"
    x = float(x)
    bad = (lo is not None and x < lo) or (hi is not None and x > hi)
    return f"{x:.{d}f}" + ("!" if bad else "")


def _ci(st: dict, d: int = 2) -> str:
    b = (st or {}).get("bootstrap", {})
    if "q05" in b:
        return f"[{_fmt(b['q05'], d)},{_fmt(b['q95'], d)}]"
    return "[--]" if b.get("n_seeds") else ""


def summary_table(res: dict, groups: tuple = ("g05", "g09"), cells: dict | None = None, title: str = "") -> str:
    """Markdown tables of a persistence result (res["cells"], or `cells`): per-group and pooled persistence,
    accumulation factors with their seed-bootstrap intervals, the coarse-sequence decay and the checkpoint quality.
    Conventions: "nan" = a summed sys_sq <= 0 (undefined); "!" = outside the range the true value must lie in
    (|rho| <= 1, 0 <= AF <= k); [q05,q95] = exact seed bootstrap over the 3^3 resamples of 3 seeds, "[--]" = some
    resample undefined (no interval)."""
    C = res["cells"] if cells is None else cells
    g1, g2 = groups

    def pr(c, fam, bn, pt):
        return C[c]["pairs"].get(fam, {}).get(bn, {}).get(pt, {})

    def rho(c, fam, bn, pt, ci=False):
        st = pr(c, fam, bn, pt)
        v = _fmt(st.get("rho_pooled"), 2, -1.0, 1.0)
        return f"{v} {_ci(st)}" if ci and st else v

    def grp(c, g, key):
        return C[c]["groups"].get(g, {}).get(key, {})

    def af(c, g, tag):
        st = grp(c, g, f"af_{tag}")
        return f"{_fmt(st.get('af_pooled'), 1, 0.0, st.get('k'))} {_ci(st, 1)}" if st else ""

    L = [f"### {title}" if title else "",
         "Persistence rho (pooled over seeds; corr = what SC subtracts, base = SC-off gradient; adj = consecutive "
         f"dense checkpoints, win = all pairs within the group, x = pairs between {g1} and {g2}; dense pools both "
         "groups by a ratio of sums, see the per-group columns and den_share_by_group)", "",
         f"| cell | r {g1} / {g2} | corr {g1} adj / win | corr {g2} adj / win | corr dense win [CI] | corr x "
         f"| base {g1} win | base {g2} win | base dense win [CI] | base x | corr-base {g1} / {g2} / x |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in C:
        L.append(" | ".join([
            f"| {c}", f"{_fmt(grp(c, g1, 'r').get('pooled'))} / {_fmt(grp(c, g2, 'r').get('pooled'))}",
            f"{rho(c, f'within:{g1}', '1', 'corr')} / {rho(c, f'within:{g1}', 'all', 'corr')}",
            f"{rho(c, f'within:{g2}', '1', 'corr')} / {rho(c, f'within:{g2}', 'all', 'corr')}",
            rho(c, "within:dense", "all", "corr", True), rho(c, f"cross:{g1}-{g2}", "all", "corr"),
            rho(c, f"within:{g1}", "all", "base"), rho(c, f"within:{g2}", "all", "base"),
            rho(c, "within:dense", "all", "base", True), rho(c, f"cross:{g1}-{g2}", "all", "base"),
            f"{rho(c, f'within:{g1}', 'all', 'corr_base')} / {rho(c, f'within:{g2}', 'all', 'corr_base')} / "
            f"{rho(c, f'cross:{g1}-{g2}', 'all', 'corr_base')} |"]))
    L += ["", "Accumulation factor AF (true value in [0, k]: k = 4 for the dense groups, 9 for seq; ~1 = rotating) "
          "[seed-bootstrap CI]; r_accum = ssqrt(accumulated corr / accumulated base); same-batch corr-base "
          "systematic cosine", "",
          f"| cell | AF corr {g1} | AF corr {g2} | AF corr seq | AF base {g1} | AF base {g2} | AF base seq "
          f"| r_accum {g1} / {g2} | same-batch corr-base {g1} / {g2} |", "|---|---|---|---|---|---|---|---|---|"]
    for c in C:
        L.append(" | ".join([
            f"| {c}", af(c, g1, "corr"), af(c, g2, "corr"), af(c, "seq", "corr"), af(c, g1, "base"),
            af(c, g2, "base"), af(c, "seq", "base"),
            f"{_fmt(grp(c, g1, 'r_accum').get('pooled'))} / {_fmt(grp(c, g2, 'r_accum').get('pooled'))}",
            f"{_fmt(grp(c, g1, 'corr_base_same_round').get('rho_pooled'), 2, -1, 1)} / "
            f"{_fmt(grp(c, g2, 'corr_base_same_round').get('rho_pooled'), 2, -1, 1)} |"]))
    ks = sorted({int(b) for c in C for b in C[c]["pairs"].get("seq", {}) if b != "all"})
    if ks:
        L += ["", "Coarse sequence: rho corr / base by index gap k (0.1 k of training; ~mean round gap)", "",
              "| cell | " + " | ".join(f"k={k}" for k in ks) + " |", "|---|" + "---|" * len(ks)]
        for c in C:
            e = C[c]["pairs"].get("seq", {})
            L.append(f"| {c} | " + " | ".join(
                f"{rho(c, 'seq', str(k), 'corr')} / {rho(c, 'seq', str(k), 'base')} "
                f"(~{e[str(k)]['gap_rounds_mean']:.0f})" if str(k) in e else "" for k in ks) + " |")
    if any("quality" in C[c] for c in C):
        L += ["", "Checkpoint quality: sys_sq <= 0 counts (linearised / naive), episode-bootstrap self-check "
              "E*[U*]/truth median [min, max] (linearised; naive), flagged (|ratio-1| > 0.1 beyond 2 se), "
              "checkpoints with one episode holding > 1/2 of the noise", "",
              "| cell | ckpts | episodes median [min,max] | corr <=0 | base <=0 | corr boot ratio | corr naive "
              "| base boot ratio | base naive | flagged corr / base | dominant ep corr / base |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]

        def qr(q):
            return f"{_fmt(q.get('median'))} [{_fmt(q.get('min'))},{_fmt(q.get('max'))}]" if q.get("n") else "-"

        for c in C:
            q = C[c].get("quality")
            if not q:
                continue
            L.append(" | ".join([
                f"| {c}", str(q["n_checkpoints"]), qr(q["episodes"]).replace(".00", ""),
                f"{q['corr_sys_nonpos']} / {q['corr_sys_nonpos_naive']}",
                f"{q['base_sys_nonpos']} / {q['base_sys_nonpos_naive']}", qr(q["corr_boot_ratio"]),
                qr(q["corr_boot_ratio_naive"]), qr(q["base_boot_ratio"]), qr(q["base_boot_ratio_naive"]),
                f"{q['corr_boot_flagged']} / {q['base_boot_flagged']}",
                f"{q['corr_dominant_episode']} / {q['base_dominant_episode']} |"]))
    return "\n".join(x for x in L if x is not None) + "\n"


def sensitivity_table(res: dict, groups: tuple = ("g05", "g09")) -> str:
    """Key numbers under each denominator variant (linearised = main; bootstrap_bias_corrected; naive): corr-corr
    within rho per group and pooled, accumulation factors of corr, r."""
    g1, g2 = groups
    var = {"linearised": res["cells"], **{k: v["cells"] for k, v in res.get("sensitivity", {}).items()}}
    L = ["| cell | variant | r " + g1 + " / " + g2 + " | corr win " + g1 + " / " + g2 + " / dense | base win "
         + g1 + " / " + g2 + " / dense | AF corr " + g1 + " / " + g2 + " / seq | AF base " + g1 + " / " + g2
         + " / seq |", "|---|---|---|---|---|---|---|"]
    for c in res["cells"]:
        for v, C in var.items():
            if c not in C:
                continue

            def rr(fam, pt):
                return _fmt(C[c]["pairs"].get(fam, {}).get("all", {}).get(pt, {}).get("rho_pooled"), 2, -1, 1)

            def a(g, tag):
                st = C[c]["groups"].get(g, {}).get(f"af_{tag}", {})
                return _fmt(st.get("af_pooled"), 1, 0.0, st.get("k"))

            def r(g):
                return _fmt(C[c]["groups"].get(g, {}).get("r", {}).get("pooled"))

            L.append(f"| {c} | {v} | {r(g1)} / {r(g2)} | {rr(f'within:{g1}', 'corr')} / {rr(f'within:{g2}', 'corr')}"
                     f" / {rr('within:dense', 'corr')} | {rr(f'within:{g1}', 'base')} / {rr(f'within:{g2}', 'base')}"
                     f" / {rr('within:dense', 'base')} | {a(g1, 'corr')} / {a(g2, 'corr')} / {a('seq', 'corr')} | "
                     f"{a(g1, 'base')} / {a(g2, 'base')} / {a('seq', 'base')} |")
    return "\n".join(L) + "\n"
