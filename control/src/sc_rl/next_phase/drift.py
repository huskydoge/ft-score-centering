"""Offline episode-level split of the SC correction (no env steps): the G2 statistic and the Stage 2 drift cells.

On a diagnostic checkpoint (pre-update learner, critic, normaliser, sampler snapshot + the complete-episode batch
that round collected; sc_rl.followup.diagnose.load_diag, which recomputes the advantage the actor used with the
run's own baseline and cap), let S_e = sum_{t in e} A_used,t g_t / N for each episode e of the batch, where N is the
batch's transition count and g_t is, per state, the score of the SC-off actor term (w z, "base"), the gradient of
the centre (m_w(s_t), "corr") or their difference ("sc").  The batch gradient is sum_e S_e.  Episodes of one batch
are (nearly) i.i.d. given (p, q, critic, normaliser), so

    sys_sq   = (||sum_e S_e||^2 - sum_e ||S_e||^2) E / (E - 1)      unbiased for ||E[sum_e S_e]||^2 (signed)
    noise    = sum_e ||S_e - mean S||^2 E / (E - 1)                 unbiased trace Var(sum_e S_e)
    cross    = (<sum S^a, sum S^b> - sum_e <S^a_e, S^b_e>) E / (E-1) unbiased <E[sum S^a], E[sum S^b]>

corr_sys_sq is the squared norm of the systematic SC drift E_q[A_used | s] m_w(s) summed over the batch; its noise
part is what SC removes or adds as a control variate.  This is the statistic of
scripts/next_phase/design_cap_check.py:episode_split (batch advantage normalisation couples episodes weakly
through mu_B, sigma_B; ignored there and here).  Each episode is evaluated on its own rows (the actor terms are
per state), which gives the same numbers as masking the full batch at a fraction of the cost.

sys_cos_base_corr = cross / sqrt(base_sys_sq corr_sys_sq) is a ratio of unbiased estimates, so it can leave
[-1, 1] when the systematic parts are small; cos_base_corr / cos_base_sc are the plain cosines of the batch totals.

G2 pools S = sum corr_sys_sq / sum base_raw^2 over seeds x checkpoints (ratio of sums, so long noisy and short
clean batches are weighted by their raw gradient size), with a seed-cluster bootstrap for the lower bound.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import torch

from ..followup import diagnose as D

DTYPE = torch.float64


def u_split(S: torch.Tensor) -> dict:
    """Systematic / noise split of a sum of E i.i.d. per-episode vectors S [E, P] (E >= 2)."""
    E = S.shape[0]
    tot = S.sum(0)
    sig2 = float(tot @ tot - (S * S).sum()) * E / (E - 1)
    noise = float(((S - S.mean(0)) ** 2).sum()) * E / (E - 1)
    return {"raw": float(tot.norm()), "sys_sq": sig2, "sys_signed": math.copysign(math.sqrt(abs(sig2)), sig2),
            "noise_var": noise}


def u_cross(Sa: torch.Tensor, Sb: torch.Tensor) -> float:
    """Unbiased <E[sum_e Sa_e], E[sum_e Sb_e]> from paired per-episode vectors."""
    E = Sa.shape[0]
    return float(Sa.sum(0) @ Sb.sum(0) - (Sa * Sb).sum()) * E / (E - 1)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    na, nb = float(a.norm()), float(b.norm())
    return float(a @ b) / (na * nb) if na > 0 and nb > 0 else float("nan")


def episode_split(d: dict, cap: float | None = None, K: int = 1024, seed: int = 5) -> dict:
    """Per-episode sums of the SC-off gradient and of the correction on a loaded diag checkpoint `d`.

    cap defaults to the run's own (d["cap"]: tis_cap, or pg_rho_bar for V-trace).  Gaussian centres use K fresh
    auxiliary draws from default_rng(seed) for all N states (the same draws as design_cap_check), sliced per
    episode."""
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
    Sb, Sc = [], []
    for e in np.unique(rows):
        idx = np.nonzero(rows == e)[0]
        terms, _ = D._terms(actor, X[idx], {k: b[k][idx] for k in keys}, cap, None if aux is None else aux[idx])
        Ae = A[idx]
        Sb.append(D._flat_grad((Ae * terms.main).sum() / N, params))
        Sc.append(D._flat_grad((Ae * terms.correction).sum() / N, params))
    Sb, Sc = torch.stack(Sb), torch.stack(Sc)
    out = {"episodes": int(Sb.shape[0]), "n": int(N), "cap": cap, "centre_k": int(K) if aux is not None else None}
    if Sb.shape[0] < 2:
        out["skip"] = "fewer than 2 episodes"
        return out
    for tag, S in (("base", Sb), ("corr", Sc), ("sc", Sb - Sc)):
        for k, v in u_split(S).items():
            out[f"{tag}_{k}"] = v
    tb, tc = Sb.sum(0), Sc.sum(0)
    out["base_corr_sys_dot"] = u_cross(Sb, Sc)
    den = math.sqrt(max(out["base_sys_sq"], 0.0) * max(out["corr_sys_sq"], 0.0))
    out["sys_cos_base_corr"] = out["base_corr_sys_dot"] / den if den > 0 else float("nan")
    out["cos_base_corr"] = _cos(tb, tc)
    out["cos_base_sc"] = _cos(tb, tb - tc)
    return out


def fraction_of(name: str) -> float:
    return int(name.split("_")[1]) / 100.0


def checkpoint_age(run_dir: Path, name: str) -> dict | None:
    """(round, behaviour version, realized lag, env steps) of a diag checkpoint, or None if it or its batch is
    missing (a run that stopped early, or a fraction not reached)."""
    run_dir = Path(run_dir)
    ck, bf = run_dir / "checkpoints" / f"{name}.pt", run_dir / "diag" / f"{name}_batch.npz"
    if not ck.exists() or not bf.exists():
        return None
    st = torch.load(ck, weights_only=False, map_location="cpu")
    if "sampler_snapshot" not in st:
        return None
    v = int(st["sampler_snapshot"].version)
    return {"round": int(st["round"]), "behavior_version": v, "realized_lag": int(st["round"]) - v,
            "env_steps": int(st["env_steps"])}


def split_checkpoint(run_dir: str, name: str, lag: int | None, K: int = 1024, seed: int = 5,
                     require_full_age: bool = True) -> dict:
    """Pool worker: one checkpoint's episode split, or a row with `skip` (missing / not at full age / too few
    episodes / error)."""
    meta = {"run_id": Path(run_dir).name, "name": name, "fraction": fraction_of(name)}
    try:
        age = checkpoint_age(Path(run_dir), name)
        if age is None:
            return {**meta, "skip": "missing"}
        meta.update(age)
        meta["full_age"] = lag is None or age["realized_lag"] == int(lag)
        if require_full_age and not meta["full_age"]:
            return {**meta, "skip": "not_full_age"}
        d = D.load_diag(Path(run_dir), name)
        if d is None:
            return {**meta, "skip": "missing"}
        meta.update({"algo": d["cfg"]["algo"], "baseline": d["cfg"].get("baseline", "critic"),
                     "sc": bool(d["cfg"].get("sc", False))})
        return {**meta, **episode_split(d, None, K, seed)}
    except Exception as e:  # noqa: BLE001 -- recorded, counted, and blocks a gate decision that needs it
        return {**meta, "skip": f"error: {e!r}"}


def pooled(rows: list[dict], n_boot: int = 0, lower_q: float = 0.10, seed: int = 0) -> dict:
    """Ratio-of-sums pooling over usable rows: S = sum corr_sys_sq / sum base_raw^2, the variance ratio
    sum sc_noise_var / sum base_noise_var, and (n_boot > 0) a seed-cluster bootstrap of S (seeds resampled with
    replacement, default_rng(seed)), whose `lower_q` quantile is the G2 lower bound."""
    use = [r for r in rows if "skip" not in r]
    seeds = sorted({r["seed"] for r in use})
    num = np.array([sum(r["corr_sys_sq"] for r in use if r["seed"] == s) for s in seeds], dtype=float)
    den = np.array([sum(r["base_raw"] ** 2 for r in use if r["seed"] == s) for s in seeds], dtype=float)
    out = {"n_checkpoints": len(use), "n_seeds": len(seeds), "seeds": seeds,
           "skipped": {}, "S": float(num.sum() / den.sum()) if len(use) and den.sum() > 0 else float("nan")}
    for r in rows:
        if "skip" in r:
            k = r["skip"] if not r["skip"].startswith("error") else "error"
            out["skipped"][k] = out["skipped"].get(k, 0) + 1
    out["x_signed_sqrt_S"] = math.copysign(math.sqrt(abs(out["S"])), out["S"]) if math.isfinite(out["S"]) \
        else float("nan")
    out["S_by_seed"] = {str(s): float(a / b) if b > 0 else float("nan") for s, a, b in zip(seeds, num, den)}
    nv_sc, nv_b = sum(r["sc_noise_var"] for r in use), sum(r["base_noise_var"] for r in use)
    out["noise_var_ratio_sc_over_base"] = float(nv_sc / nv_b) if nv_b > 0 else float("nan")
    bss = sum(r["base_sys_sq"] for r in use)
    out["base_sys_sq_over_base_raw_sq"] = float(bss / den.sum()) if len(use) and den.sum() > 0 else float("nan")
    out["sys_dot_over_base_raw_sq"] = (float(sum(r["base_corr_sys_dot"] for r in use) / den.sum())
                                       if len(use) and den.sum() > 0 else float("nan"))
    out["episodes_median"] = float(np.median([r["episodes"] for r in use])) if use else float("nan")
    if n_boot and len(seeds):
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(seeds), size=(int(n_boot), len(seeds)))
        Sb = num[idx].sum(1) / den[idx].sum(1)
        out["bootstrap"] = {"resamples": int(n_boot), "seed": seed, "lower_q": lower_q,
                            "lower_bound": float(np.quantile(Sb, lower_q)), "median": float(np.median(Sb))}
    return out


# ----------------------------------------------------------------------------
# process pool
# ----------------------------------------------------------------------------


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def run_pool(fn, jobs: list[tuple], workers: int, log=None, what: str = "jobs") -> list:
    """fn(*job) for every job, in job order; `workers` single-thread spawn processes (inline if workers <= 1).
    A job that raises returns {"skip": "error: ..."} instead of stopping the pool."""
    if not jobs:
        return []
    if workers <= 1 or len(jobs) == 1:
        torch.set_num_threads(1)
        return [fn(*j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    out: list = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=min(int(workers), len(jobs)), mp_context=mp.get_context("spawn"),
                             initializer=_init_worker) as ex:
        futs = {ex.submit(fn, *j): i for i, j in enumerate(jobs)}
        done, step = 0, max(1, len(jobs) // 10)
        for f in as_completed(futs):
            i = futs[f]
            try:
                out[i] = f.result()
            except Exception as e:  # noqa: BLE001
                out[i] = {"skip": f"error: {e!r}"}
            done += 1
            if log and (done % step == 0 or done == len(jobs)):
                log(f"  {what}: {done}/{len(jobs)}")
    return out


# ----------------------------------------------------------------------------
# Stage 2: drift cells
# ----------------------------------------------------------------------------


def cell_of_run_id(run_id: str) -> str:
    """fu.<block>.<task>.<method>.<rest...>.s<seed> -> <block>.<task>.<algo>.<rest...> (method -> algo)."""
    p = run_id.split(".")
    algo = p[3][:-3] if p[3].endswith("_sc") else p[3]
    return ".".join([p[1], p[2], algo] + p[4:-1])


def drift_cells(targets: list[dict], workers: int, K: int = 1024, seed: int = 5, log=None) -> dict:
    """targets: {run_dir, run_id, cell, arm, seed, lag, names, label}.  Per checkpoint the episode split (full
    age only), pooled per (cell, arm): S and its signed sqrt (the dose-response x on the SC-off arm), the
    same-batch variance ratio sum sc_noise_var / sum base_noise_var, and the median systematic cosine between the
    SC-off gradient and the drift.  Offline (no env steps)."""
    jobs, meta = [], []
    for t in targets:
        for name in t["names"]:
            jobs.append((str(t["run_dir"]), name, t["lag"], K, seed, True))
            meta.append(t)
    rows = run_pool(split_checkpoint, jobs, workers, log, "drift checkpoints")
    for r, t in zip(rows, meta):
        r.update({"cell": t["cell"], "arm": t["arm"], "seed": t["seed"]})
    cells: dict = {}
    for key in sorted({(t["cell"], t["arm"]) for t in targets}):
        rr = [r for r in rows if (r["cell"], r["arm"]) == key]
        c = cells.setdefault(key[0], {"label": next((t.get("label") for t in targets if t["cell"] == key[0]), None)})
        c[key[1]] = pooled(rr)
        vals = [r["sys_cos_base_corr"] for r in rr if "skip" not in r and math.isfinite(r["sys_cos_base_corr"])]
        c[key[1]]["sys_cos_base_corr_median"] = float(np.median(vals)) if vals else float("nan")
    return {"cells": cells, "rows": rows, "centre_k": K, "aux_seed": seed,
            "statistic": "S = sum corr_sys_sq / sum base_raw^2 (episode U-statistic), pooled over seeds x checkpoints"}
