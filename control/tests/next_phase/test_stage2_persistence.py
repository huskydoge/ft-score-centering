"""Stage 2 persistence (sc_rl.next_phase.stage2.persistence): equality of the per-episode split (naive_* fields)
with sc_rl.next_phase.drift on real pilot checkpoints, the batch-normalisation linearisation (unbiased where the
naive U-statistic is not; the Gram-matrix episode bootstrap equals a direct one), unbiasedness of the
cross-checkpoint estimator and of the accumulation factor on synthetic vectors, flags, determinism, and the CLI."""

from __future__ import annotations

import itertools
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from sc_rl.next_phase import drift as DR
from sc_rl.next_phase.stage2 import persistence as PS

torch.set_num_threads(1)
REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "results" / "next_phase" / "runs"
LUNAR = RUNS / "fu.pilot_stress.lunar.tis_gae.L16.c1.N.s0"
HOPPER = RUNS / "fu.pilot_stress.hopper.tis_gae.L4.c1.N.K16.s0"
LUNAR_Z = RUNS / "fu.pilot_stress.lunar.tis_gae.L16.c1.Z.s0"
VTRACE = RUNS / "fu.pilot_stress.hopper.vtrace.L4.c1.N.K16.s0"
needs_pilots = pytest.mark.skipif(not ((LUNAR / "checkpoints" / "diag_050.pt").exists()
                                       and (HOPPER / "checkpoints" / "diag_050.pt").exists()),
                                  reason="pilot diag checkpoints not available")
KEYS = [f"{t}_{k}" for t in ("base", "corr") for k in ("raw", "sys_sq", "sys_signed", "noise_var")] + \
    ["base_corr_sys_dot", "sys_cos_base_corr"]


def _close(a: float, b: float, rel: float = 1e-10) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-300)


# ----------------------------------------------------------------------------
# equality with drift (real pilot checkpoints)
# ----------------------------------------------------------------------------


@needs_pilots
@pytest.mark.parametrize("run,lag,name", [(LUNAR, 16, "diag_050"), (LUNAR, 16, "diag_052"), (HOPPER, 4, "diag_050")],
                         ids=["lunar_categorical_050", "lunar_categorical_052", "hopper_gaussian_050"])
def test_equals_drift_split(run, lag, name):
    ref = DR.split_checkpoint(str(run), name, lag, 1024, 5)
    assert "skip" not in ref
    got = PS.checkpoint_record(str(run), name, lag, K=1024, aux_seed=5, return_vectors=True, boot=0)
    assert "skip" not in got
    for k in ("episodes", "n", "cap", "centre_k", "round", "env_steps", "realized_lag"):
        assert got[k] == ref[k], k
    for k in KEYS:                         # drift's statistics are the naive_* fields; raw = ||T|| is shared
        mine = got[k] if k.endswith("_raw") else got[f"naive_{k}"]
        assert _close(mine, ref[k]), (k, mine, ref[k])
    assert got["linearised"] and got["norm_coupling"].startswith("linearised")
    assert got["base_sys_sq"] != got["naive_base_sys_sq"] and got["corr_sys_sq"] != got["naive_corr_sys_sq"]
    for t in ("base", "corr"):            # same total, so ||T||^2 - noise_var holds for both statistics
        for pre in ("", "naive_"):
            assert _close(got[f"{t}_raw"] ** 2 - got[f"{pre}{t}_noise_var"], got[f"{pre}{t}_sys_sq"], 1e-8)
    assert _close(float(np.linalg.norm(got["T_base"])), ref["base_raw"])
    assert _close(float(np.linalg.norm(got["T_corr"])), ref["corr_raw"])
    assert got["T_base"].shape == got["T_corr"].shape == (got["n_params"],)


@needs_pilots
def test_per_checkpoint_aux_seed_changes_only_the_gaussian_centre():
    a = PS.checkpoint_record(str(HOPPER), "diag_050", 4, K=1024, aux_seed=5, return_vectors=True, boot=0)
    b = PS.checkpoint_record(str(HOPPER), "diag_050", 4, K=1024, return_vectors=True, boot=0)
    assert b["aux_seed"] == PS.aux_seed_for(HOPPER.name, "diag_050") != 5
    np.testing.assert_array_equal(a["T_base"], b["T_base"])          # the SC-off term has no auxiliary draws
    assert not np.array_equal(a["T_corr"], b["T_corr"])
    # same centre up to K = 1024 Monte Carlo error
    rel = np.linalg.norm(a["T_corr"] - b["T_corr"]) / np.linalg.norm(a["T_corr"])
    assert rel < 0.2


@needs_pilots
def test_not_full_age_and_missing_are_skipped():
    r = PS.checkpoint_record(str(LUNAR), "diag_050", 3, K=16)
    assert r["skip"] == "not_full_age" and r["realized_lag"] == 16
    assert PS.checkpoint_record(str(LUNAR), "diag_099", 16)["skip"] == "missing"


# ----------------------------------------------------------------------------
# determinism and cache
# ----------------------------------------------------------------------------


def test_aux_seed_deterministic_and_distinct():
    s = {PS.aux_seed_for(r, n) for r in ("fu.a.x.y.s0", "fu.a.x.y.s1") for n in ("diag_050", "diag_051")}
    assert len(s) == 4 and all(0 <= x < 2 ** 63 for x in s)
    assert PS.aux_seed_for("fu.a.x.y.s0", "diag_050") == PS.aux_seed_for("fu.a.x.y.s0", "diag_050")
    assert PS.cell_of("fu.pilot_stress.lunar.tis_gae.L16.c1.N.s2") == "lunar.tis_gae.L16.c1.N"
    assert PS.cell_of("fu.np_main.hopper.tis_gae_sc.L4.c1.N.K16.s301") == "hopper.tis_gae_sc.L4.c1.N.K16"


@needs_pilots
def test_determinism_and_cache(tmp_path):
    c1, c2 = tmp_path / "c1", tmp_path / "c2"
    kw = dict(K=256, return_vectors=True, boot=200)
    a = PS.checkpoint_record(str(HOPPER), "diag_051", 4, cache_dir=str(c1), **kw)
    b = PS.checkpoint_record(str(HOPPER), "diag_051", 4, cache_dir=str(c1), **kw)
    c = PS.checkpoint_record(str(HOPPER), "diag_051", 4, cache_dir=str(c2), **kw)
    assert a["cache_hit"] is False and b["cache_hit"] is True and c["cache_hit"] is False
    for x in (b, c):
        np.testing.assert_array_equal(a["T_base"], x["T_base"])
        np.testing.assert_array_equal(a["T_corr"], x["T_corr"])
        for k in KEYS + ["naive_corr_sys_sq", "corr_sys_sq_bc", "corr_boot_ratio", "base_boot_bias"]:
            assert a[k] == x[k] or (math.isnan(a[k]) and math.isnan(x[k])), k
    # a different K or boot is a different cache key (recomputed, not reused)
    d = PS.checkpoint_record(str(HOPPER), "diag_051", 4, K=64, cache_dir=str(c1), return_vectors=True, boot=200)
    assert d["cache_hit"] is False and not np.array_equal(a["T_corr"], d["T_corr"])
    f = PS.checkpoint_record(str(HOPPER), "diag_051", 4, K=256, cache_dir=str(c1), boot=100)
    assert f["cache_hit"] is False and f["corr_sys_sq"] == a["corr_sys_sq"] and f["boot_resamples"] == 100
    # a cached row is not reused for another lag
    e = PS.checkpoint_record(str(HOPPER), "diag_051", 16, K=256, cache_dir=str(c1))
    assert e["skip"] == "not_full_age"


# ----------------------------------------------------------------------------
# synthetic: unbiasedness of the cross-checkpoint estimator and the accumulation factor
# ----------------------------------------------------------------------------


def _record(run_id, name, rnd, seed, Sb, Sc, cell="toy"):
    r = {"run_id": run_id, "name": name, "round": rnd, "env_steps": 100 * rnd, "seed": seed, "cell": cell,
         **PS.checkpoint_stats(torch.as_tensor(Sb), torch.as_tensor(Sc))}
    r["T_base"], r["T_corr"] = np.asarray(Sb).sum(0), np.asarray(Sc).sum(0)
    return r


def _episodes(rng, mu, E, sigma):
    """E i.i.d. per-episode vectors whose sum has mean mu (heteroscedastic, non-Gaussian noise)."""
    P = mu.shape[0]
    noise = sigma * (rng.standard_normal((E, P)) * rng.uniform(0.5, 1.5, (E, 1)) + rng.exponential(1.0, (E, P)) - 1.0)
    return mu[None, :] / E + noise


def _means(kind, k, P, rng):
    base = rng.standard_normal(P)
    if kind == "persistent":
        return [base.copy() for _ in range(k)]
    if kind == "rotating":
        q, _ = np.linalg.qr(rng.standard_normal((P, k)))
        return [q[:, i] * np.linalg.norm(base) for i in range(k)]
    if kind == "alternating":
        return [base * (-1) ** i for i in range(k)]
    raise ValueError(kind)


def test_cross_checkpoint_estimator_unbiased():
    rng = np.random.default_rng(1)
    P, E, k, R = 5, 7, 3, 4000
    mu_c = [rng.standard_normal(P) for _ in range(k)]
    mu_b = [m + 0.7 * rng.standard_normal(P) for m in mu_c]
    acc = {key: [] for key in ("dot_corr", "dot_base", "dot_corr_base_fwd", "dot_corr_base_bwd")}
    for rep in range(R):
        recs = [_record("r", f"diag_{i:03d}", i, 0, _episodes(rng, mu_b[i], E, 0.6), _episodes(rng, mu_c[i], E, 0.6))
                for i in range(k)]
        for (i, a), (j, b) in itertools.combinations(enumerate(recs), 2):
            p = PS.pair_stats(a, b)
            for key in acc:
                acc[key].append((i, j, p[key]))
    truth = {"dot_corr": lambda i, j: mu_c[i] @ mu_c[j], "dot_base": lambda i, j: mu_b[i] @ mu_b[j],
             "dot_corr_base_fwd": lambda i, j: mu_c[i] @ mu_b[j], "dot_corr_base_bwd": lambda i, j: mu_c[j] @ mu_b[i]}
    for key, vals in acc.items():
        for i, j in itertools.combinations(range(k), 2):
            x = np.array([v for a, b, v in vals if (a, b) == (i, j)])
            se = x.std(ddof=1) / math.sqrt(len(x))
            assert abs(x.mean() - truth[key](i, j)) < 4.5 * se, (key, i, j, x.mean(), truth[key](i, j), se)


def test_within_checkpoint_sys_sq_unbiased():
    rng = np.random.default_rng(2)
    mu = rng.standard_normal(4)
    x = np.array([PS.checkpoint_stats(torch.as_tensor(_episodes(rng, mu, 6, 0.5)),
                                      torch.as_tensor(_episodes(rng, mu, 6, 0.5)))["base_sys_sq"] for _ in range(6000)])
    assert abs(x.mean() - mu @ mu) < 4.5 * x.std(ddof=1) / math.sqrt(len(x))


@pytest.mark.parametrize("kind,af_true", [("persistent", 4.0), ("rotating", 1.0), ("alternating", 0.0)])
def test_accumulation_factor(kind, af_true):
    """E[numerator] = ||sum mu||^2, E[denominator] = sum ||mu||^2, and the pooled ratio over many replicates
    (treated as seeds) recovers the true factor: k persistent, 1 rotating, 0 alternating (k = 4, equal sizes)."""
    rng = np.random.default_rng({"persistent": 3, "rotating": 4, "alternating": 5}[kind])
    P, E, k, R = 6, 8, 4, 1500
    mus = _means(kind, k, P, rng)
    num_true = float(np.sum(mus, 0) @ np.sum(mus, 0))
    den_true = float(sum(m @ m for m in mus))
    assert abs(num_true / den_true - af_true) < 1e-9
    nums, dens, recs = [], [], []
    for rep in range(R):
        rr = [_record(f"r{rep}", f"diag_{50 + i:03d}", 10 + i, rep, _episodes(rng, mus[i], E, 0.4),
                      _episodes(rng, 0.3 * mus[i], E, 0.3 * 0.4)) for i in range(k)]
        n, d = PS.accumulation(rr, "base", {})
        nums.append(n)
        dens.append(d)
        recs += rr
    nums, dens = np.array(nums), np.array(dens)
    for x, t in ((nums, num_true), (dens, den_true)):
        assert abs(x.mean() - t) < 4.5 * x.std(ddof=1) / math.sqrt(R), (kind, x.mean(), t)
    # through the full summary (replicates = seeds): pooled AF of base and corr, r and r_accum
    groups = {"g": tuple(f"diag_{50 + i:03d}" for i in range(k))}
    out = PS.summarize(recs, groups, (), n_boot=50)
    g = out["cells"]["toy"]["groups"]["g"]
    assert abs(g["af_base"]["af_pooled"] - float(nums.sum() / dens.sum())) < 1e-9
    tol = 0.15 * max(af_true, 1.0)
    assert abs(g["af_base"]["af_pooled"] - af_true) < tol
    assert abs(g["af_corr"]["af_pooled"] - af_true) < tol             # corr: 0.3x the mean and the noise
    assert abs(g["r"]["pooled"] - 0.3) < 0.05
    if kind != "alternating":
        assert abs(g["r_accum"]["pooled"] - 0.3) < 0.08
    # the pairs' persistence: +1 persistent, 0 rotating, alternating sign by index gap
    pairs = out["cells"]["toy"]["pairs"]["within:g"]
    want = {"persistent": {1: 1.0, 2: 1.0, 3: 1.0}, "rotating": {1: 0.0, 2: 0.0, 3: 0.0},
            "alternating": {1: -1.0, 2: 1.0, 3: -1.0}}[kind]
    for gap, w in want.items():
        assert abs(pairs[str(gap)]["base"]["rho_pooled"] - w) < 0.1, (kind, gap)


def test_pool_items_and_bootstrap():
    items = {0: [(1.0, 2.0, 2.0)], 1: [(0.5, 1.0, 1.0), (0.2, 1.0, 1.0)], 2: [(0.3, -1.0, 1.0)]}
    p = PS.pool_items(items)
    assert abs(p["rho_pooled"] - 2.0 / math.sqrt(3.0 * 5.0)) < 1e-12
    assert p["per_seed"]["0"] == 0.5 and math.isnan(p["per_seed"]["2"])
    assert p["n_items"] == 4 and p["n_items_flagged"] == 1
    b = p["bootstrap"]
    assert b["resamples"] == 27 and "exact" in b["method"] and "3 pilot seeds" in b["label"]
    assert b["n_nan"] == 7               # den_a = 2 (#0 + #1) - #2 <= 0: (2, 2, 2) and the 6 with two 2s
    assert "q05" not in b and b["finite_only"]["q05"] <= b["finite_only"]["q95"]   # NaN resamples: no interval
    full = PS.pool_items({0: [(1.0, 2.0, 2.0)], 1: [(0.5, 1.0, 1.0)], 2: [(0.3, 1.0, 1.0)]})["bootstrap"]
    assert full["n_nan"] == 0 and full["q05"] <= 1.8 / 4.0 <= full["q95"] and "finite_only" not in full
    many = PS.seed_bootstrap(np.ones((10, 2)), lambda v: v[0] / v[1], n_boot=100)
    assert many["resamples"] == 100 and many["q50"] == 1.0


def test_families():
    g, s = PS.DEFAULT_GROUPS, PS.DEFAULT_SEQUENCE
    assert set(map(tuple, PS.families_of(("diag_050", "diag_051"), g, s))) == {
        ("within:g05", "1"), ("within:g05", "all"), ("within:dense", "1"), ("within:dense", "all")}
    assert set(map(tuple, PS.families_of(("diag_050", "diag_090"), g, s))) == {
        ("cross:g05-g09", "all"), ("seq", "4"), ("seq", "all")}
    assert PS.families_of(("diag_051", "diag_060"), g, s) == []


def test_flag_nonpositive_sys():
    rng = np.random.default_rng(6)
    a = _record("r", "diag_050", 1, 0, _episodes(rng, np.zeros(3), 4, 1.0), _episodes(rng, np.zeros(3), 4, 1.0))
    b = _record("r", "diag_051", 2, 0, _episodes(rng, np.ones(3), 4, 0.01), _episodes(rng, np.ones(3), 4, 0.01))
    a["corr_sys_sq"] = -abs(a["corr_sys_sq"])
    p = PS.pair_stats(a, b)
    assert p["flag_sys_nonpos"] and math.isnan(p["rho_corr"]) and math.isnan(p["rho_corr_base_fwd"])


# ----------------------------------------------------------------------------
# batch advantage normalisation: linearisation and the episode bootstrap
# ----------------------------------------------------------------------------

_C = np.array([1.0, -0.5, 0.3, 0.0])       # E[g] != 0 (as m_w under truncation): the mu_B coupling matters
_B = np.array([0.2, 0.1, -0.3, 0.05])


def _steps(rng, E):
    """Per-step raw advantages a_t and score-like vectors g_t of E episodes with an episode effect."""
    a, g, row = [], [], []
    for e in range(E):
        n = int(rng.integers(5, 40))
        ge = _C + rng.standard_normal((n, _C.shape[0]))
        a.append(rng.standard_normal() * 1.5 + ge @ _B + 0.5 * rng.standard_normal(n) + 0.7)
        g.append(ge)
        row += [e] * n
    return np.concatenate(a), np.concatenate(g), np.array(row)


def _norm_batch(a, g, row, eps=1e-8, N=None):
    """The trainer's normalisation (population std) and the per-episode vectors: (S [E, P], Y [E, P], coupling)."""
    N = len(a) if N is None else N
    mu, s = float(a.mean()), float(a.std())
    A = (a - mu) / (s + eps)
    E = int(row.max()) + 1
    S = np.stack([(A[row == e, None] * g[row == e]).sum(0) / N for e in range(E)])
    Y = np.stack([g[row == e].sum(0) / N for e in range(E)])
    al, be = PS.normalisation_weights(A, row, (mu, s), eps)
    cp = {"G1b": torch.as_tensor(Y.sum(0)), "G1c": torch.as_tensor(Y.sum(0)), "alpha": al, "beta": be}
    return S, Y, A, cp


def test_normalisation_weights_and_linearise_preserve_the_total():
    rng = np.random.default_rng(7)
    a, g, row = _steps(rng, 6)
    S, Y, A, cp = _norm_batch(a, g, row)
    assert abs(cp["alpha"].sum()) < 1e-12 and abs(cp["beta"].sum()) < 1e-12
    psi = PS.linearise(torch.as_tensor(S), cp["G1b"], cp["alpha"], cp["beta"])
    np.testing.assert_allclose(psi.sum(0).numpy(), S.sum(0), atol=1e-14)
    assert PS.normalisation_weights(A, row, None, 1e-8) is None                 # V-trace: no normalisation
    # the influence of each episode on (mu_B, sigma_B) matches finite differences of the batch statistics
    mu, s, eps, N = float(a.mean()), float(a.std()), 1e-8, len(a)
    w = 1.0 + 1e-6 * (row == 2)                                                  # up-weight episode 2
    mu_w = (w * a).sum() / w.sum()
    s_w = math.sqrt((w * (a - mu_w) ** 2).sum() / w.sum())
    d_mu, d_s = (mu_w - mu) / 1e-6, (s_w - s) / 1e-6
    assert abs(d_mu - (s + eps) * cp["alpha"][2]) < 1e-4 * (1 + abs(d_mu))
    assert abs(d_s - (s + eps) * cp["beta"][2]) < 1e-4 * (1 + abs(d_s))


def test_linearised_sys_sq_unbiased_under_batch_normalisation():
    """The naive U-statistic (drift) is biased when the batch normalisation couples the episodes; the linearised
    one recovers ||E T||^2 (first order: a few per cent at E = 12)."""
    rng = np.random.default_rng(8)
    E, R = 12, 6000
    nai, lin, T = [], [], []
    for _ in range(R):
        a, g, row = _steps(rng, E)
        S, Y, A, cp = _norm_batch(a, g, row)
        St = torch.as_tensor(S)
        st = PS.checkpoint_stats(St, St, cp)
        nai.append(st["naive_base_sys_sq"])
        lin.append(st["base_sys_sq"])
        T.append(S.sum(0))
        assert st["linearised"] and st["base_raw"] == st["corr_raw"]
    T = np.array(T)
    truth = float(T[: R // 2].mean(0) @ T[R // 2:].mean(0))
    nai, lin = np.array(nai), np.array(lin)
    se = lin.std(ddof=1) / math.sqrt(R)
    assert abs(nai.mean() / truth - 1) > 0.3, nai.mean() / truth
    assert abs(lin.mean() - truth) < 0.05 * truth + 3 * se, (lin.mean() / truth, se / truth)


def _direct_bootstrap(a, g, row, eps, R, seed):
    """Reference for coupling_bootstrap: rebuild every resample from its steps (re-normalised, N fixed)."""
    E, N = int(row.max()) + 1, len(a)
    rng = np.random.default_rng(seed)
    u_lin, u_nai, Ts = [], [], []
    for _ in range(R):
        sel = rng.integers(0, E, E)
        aa = np.concatenate([a[row == e] for e in sel])
        gg = np.concatenate([g[row == e] for e in sel])
        rr = np.concatenate([np.full((row == e).sum(), i) for i, e in enumerate(sel)])
        S, Y, A, cp = _norm_batch(aa, gg, rr, eps, N=N)
        st = PS.checkpoint_stats(torch.as_tensor(S), torch.as_tensor(S), cp)
        u_lin.append(st["base_sys_sq"])
        u_nai.append(st["naive_base_sys_sq"])
        Ts.append(S.sum(0))
    Ts = np.array(Ts)
    return float(np.mean(u_lin)), float(np.mean(u_nai)), float(Ts[: R // 2].mean(0) @ Ts[R // 2:].mean(0))


def test_coupling_bootstrap_equals_direct():
    rng = np.random.default_rng(9)
    eps = 1e-8
    a, g, row = _steps(rng, 7)
    S, Y, A, cp = _norm_batch(a, g, row, eps)
    E = S.shape[0]
    SA = np.array([A[row == e].sum() for e in range(E)])
    SA2 = np.array([(A[row == e] ** 2).sum() for e in range(E)])
    n = np.array([(row == e).sum() for e in range(E)], dtype=float)
    got = PS.coupling_bootstrap({"base": (S, Y)}, SA, SA2, n, float(a.std()), eps, R=300, seed=[3, 1])
    ref = _direct_bootstrap(a, g, row, eps, 300, [3, 1])
    b = got["base"]
    assert got["n_bad"] == 0 and got["E"] == E
    for x, y in ((b["mean_u"], ref[0]), (b["mean_u_naive"], ref[1]), (b["truth"], ref[2])):
        assert abs(x - y) <= 1e-9 * max(abs(x), abs(y)), (x, y)


@needs_pilots
def test_real_checkpoint_bootstrap_self_check():
    """Lunar c1.Z s0 diag_050 (41 episodes): the naive base statistic is ~0.62 of the bootstrap truth (the review's
    number), the linearised one within a few per cent of 1."""
    if not (LUNAR_Z / "checkpoints" / "diag_050.pt").exists():
        pytest.skip("Lunar c1.Z pilot checkpoint not available")
    r = PS.checkpoint_record(str(LUNAR_Z), "diag_050", 16, boot=1500)
    assert "skip" not in r and r["episodes"] == 41
    assert 0.55 < r["base_boot_ratio_naive"] < 0.70 and 0.70 < r["corr_boot_ratio_naive"] < 0.83
    assert abs(r["base_boot_ratio"] - 1) < 0.06 and abs(r["corr_boot_ratio"] - 1) < 0.04
    assert not r["base_boot_flag"] and not r["corr_boot_flag"]
    assert r["corr_sys_sq_bc"] == r["corr_sys_sq"] - r["corr_boot_bias"]
    assert 0 < r["corr_infl_max_share"] < 0.5 and r["corr_episodes_eff"] > 5


@needs_pilots
def test_vtrace_has_no_coupling():
    if not (VTRACE / "checkpoints" / "diag_050.pt").exists():
        pytest.skip("V-trace pilot checkpoint not available")
    r = PS.checkpoint_record(str(VTRACE), "diag_050", 4, K=64, boot=100)
    assert not r["linearised"] and r["boot"].startswith("none")
    for t in ("base", "corr"):
        assert r[f"{t}_sys_sq"] == r[f"naive_{t}_sys_sq"] == r[f"{t}_sys_sq_bc"]


# ----------------------------------------------------------------------------
# flags, variants, tables
# ----------------------------------------------------------------------------


def test_range_flags_and_shares():
    p = PS.pool_items({0: [(3.0, 1.0, 1.0)], 1: [(0.1, 1.0, 3.0)], 2: [(0.2, 2.0, 2.0)]}, n_boot=10)
    assert abs(p["rho_pooled"] - 3.3 / math.sqrt(4.0 * 6.0)) < 1e-12 and not p["rho_out_of_range"]
    assert p["n_seed_out_of_range"] == 1 and p["n_seed_undefined"] == 0
    assert abs(sum(p["den_share_by_seed"].values()) - 1) < 1e-12 and p["max_den_share"] == 0.4
    q = PS.pool_items({0: [(3.0, 1.0, 1.0)]}, n_boot=10)
    assert q["rho_out_of_range"] and q["max_den_share"] == 1.0
    # AF above k = 2 (dot much larger than both sys_sq) and an undefined seed
    recs = {0: [{"name": "a", "corr_sys_sq": 1.0, "base_sys_sq": 1.0, "base_corr_sys_dot": 0.0,
                 "r_corr_over_base": 1.0},
                {"name": "b", "corr_sys_sq": 1.0, "base_sys_sq": 1.0, "base_corr_sys_dot": 0.0,
                 "r_corr_over_base": 1.0}]}
    dots = {0: {"corr": {("a", "b"): 3.0}, "base": {("a", "b"): 0.5}}}
    g = PS.group_summary(recs, dots, n_boot=10)
    assert g["af_corr"]["af_pooled"] == 4.0 and g["af_corr"]["k"] == 2 and g["af_corr"]["af_out_of_bounds"]
    assert g["af_corr"]["n_seed_out_of_bounds"] == 1 and not g["af_base"]["af_out_of_bounds"]
    assert g["af_base"]["af_pooled"] == 1.5


def test_variants_tables_and_group_shares():
    rng = np.random.default_rng(10)
    mus = _means("persistent", 4, 5, rng)
    recs = []
    for seed in range(3):
        for gi, off in enumerate((50, 90)):
            for i in range(4):
                r = _record(f"r{seed}", f"diag_{off + i:03d}", 10 + 40 * gi + i, seed,
                            _episodes(rng, mus[i] * (3.0 if gi else 1.0), 8, 0.3),
                            _episodes(rng, 0.5 * mus[i], 8, 0.15))
                for t in ("base", "corr"):
                    r[f"{t}_sys_sq_bc"] = r[f"{t}_sys_sq"]
                    r[f"{t}_boot_ratio"], r[f"{t}_boot_ratio_naive"] = 1.0, 0.8
                    r[f"{t}_infl_max_share"] = 0.2
                recs.append(r)
    out = PS.summarize(recs, PS.DEFAULT_GROUPS, (), n_boot=10)
    c = out["cells"]["toy"]
    sh = c["pairs"]["within:dense"]["all"]["base"]["den_share_by_group"]
    assert set(sh) == {"g05", "g09"} and abs(sum(sh.values()) - 1) < 1e-12 and sh["g09"] > 0.8   # 9x the sys_sq
    assert c["quality"]["n_checkpoints"] == 24 and c["quality"]["corr_boot_ratio"]["median"] == 1.0
    nai = PS.summarize(PS.with_variant(recs, "naive"), PS.DEFAULT_GROUPS, (), n_boot=10)["cells"]["toy"]
    assert nai["groups"]["g05"]["af_corr"]["af_pooled"] == c["groups"]["g05"]["af_corr"]["af_pooled"]  # no coupling
    md = PS.summary_table({"cells": out["cells"]}, title="toy")
    assert "### toy" in md and "| toy |" in md and "AF corr g05" in md
    res = {"cells": out["cells"], "sensitivity": {"naive": {"cells": {"toy": nai}}}}
    st = PS.sensitivity_table(res)
    assert "| toy | linearised |" in st and "| toy | naive |" in st
    assert PS._fmt(1.2, 2, -1, 1) == "1.20!" and PS._fmt(None) == "nan" and PS._fmt(4.5, 1, 0, 4) == "4.5!"


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def _cli(args, tmp_path):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, str(REPO / "scripts" / "next_phase" / "persistence.py"), *args],
                          capture_output=True, text=True, env=env, cwd=str(tmp_path), timeout=600)


def test_cli_refuses_results_and_configs(tmp_path):
    for bad in (REPO / "results" / "x.json", REPO / "configs" / "next_phase" / "x.json"):
        r = _cli(["--out", str(bad)], tmp_path)
        assert r.returncode == 2 and "refuse" in r.stderr
        assert not bad.exists()
    bad = REPO / "results" / "x_table.md"
    r = _cli(["--out", str(tmp_path / "ok.json"), "--table", str(bad)], tmp_path)
    assert r.returncode == 2 and "refuse" in r.stderr and not bad.exists()


@needs_pilots
def test_cli_small(tmp_path):
    out = tmp_path / "p.json"
    r = _cli(["--glob", str(LUNAR), "--groups", "a:diag_050,diag_051,diag_052;b:diag_090,diag_091",
              "--sequence", "diag_010,diag_020", "--workers", "1", "--n-boot", "10", "--boot", "100",
              "--out", str(out)], tmp_path)
    assert r.returncode == 0, r.stderr
    res = json.loads(out.read_text())
    assert res["settings"]["followup_code_hash"] and res["skipped"] == {} and res["settings"]["schema"] == 2
    assert res["settings"]["checkpoint_bootstrap_resamples"] == 100
    assert len(res["checkpoints"]) == 7 and len(res["pairs"]) == 3 + 1 + 6 + 1
    cell = res["cells"]["lunar.tis_gae.L16.c1.N"]
    assert set(cell["pairs"]) == {"within:a", "within:b", "within:dense", "cross:a-b", "seq"}
    assert set(cell["groups"]) == {"a", "b", "seq"} and cell["quality"]["n_checkpoints"] == 7
    assert set(res["sensitivity"]) == {"bootstrap_bias_corrected", "naive"}
    assert set(res["sensitivity"]["naive"]["cells"]) == {"lunar.tis_gae.L16.c1.N"}
    assert all(c["boot_resamples"] == 100 and "corr_boot_ratio" in c for c in res["checkpoints"])
    assert (tmp_path / "p_cache" / LUNAR.name / "diag_051.npz").exists()
    md = (tmp_path / "p_table.md").read_text()
    assert "lunar.tis_gae.L16.c1.N" in md and "Denominator sensitivity" in md and "| bootstrap_bias_corrected |" in md
