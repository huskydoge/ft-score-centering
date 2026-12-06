"""Paired statistics of the next-phase analysis plan (DESIGN.md section 5).

Per seed d = AUC(SC-on) - AUC(SC-off) on complete pairs.  Test: two-sided Monte Carlo sign-flip on the mean,
B = 10^6 random sign vectors from numpy default_rng(12345), p = (1 + #{|T*| >= |T|}) / (1 + B) (the exact
enumeration of sc_rl.analysis is infeasible at n >= 30); MC SE sqrt(p (1 - p) / B) is reported.  Intervals: 95 %
paired t and a percentile bootstrap.  Families are Holm-adjusted.  Interaction contrasts are per-seed differences
of two cells' d on the seeds both cells share.  Failures are never imputed; a rank test in which a failed run takes
the worst rank is the pre-registered sensitivity check.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..analysis import bootstrap_interval, holm, t_interval

__all__ = ["sign_flip_mc", "sign_flip_exact", "t_ci", "bootstrap_ci", "holm", "paired", "interaction", "summarize",
           "worst_rank_test", "unstable", "arm_values"]


def _tol(d: np.ndarray) -> float:
    return 1e-12 * max(1.0, float(np.abs(d).sum()))


def sign_flip_mc(d, flips: int = 1_000_000, seed: int = 12345, chunk_elems: int = 1 << 23) -> dict:
    """Two-sided Monte Carlo sign-flip test of mean(d) = 0, vectorised in chunks of ~chunk_elems signs."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n == 0:
        return {"p": float("nan"), "n": 0, "flips": int(flips)}
    T = abs(float(d.sum()))
    tol = _tol(d)
    rng = np.random.default_rng(seed)
    chunk = max(1, min(int(flips), chunk_elems // n))
    count, done = 0, 0
    while done < flips:
        b = min(chunk, int(flips) - done)
        s = rng.integers(0, 2, size=(b, n), dtype=np.int8).astype(np.float64) * 2.0 - 1.0
        count += int((np.abs(s @ d) >= T - tol).sum())
        done += b
    p = (1 + count) / (1 + int(flips))
    return {"p": p, "mc_se": math.sqrt(p * (1 - p) / int(flips)), "count": count, "flips": int(flips),
            "seed": seed, "n": n, "statistic": "|sum d|", "two_sided": True}


def sign_flip_exact(d, chunk_rows: int = 1 << 16) -> float:
    """Exact two-sided sign-flip p (all 2^n sign vectors, identity included); n <= 24.

    The sign vectors are enumerated in blocks of `chunk_rows` (row i of the full table is the binary expansion
    of i), so peak memory is ~ chunk_rows x n x 8 B x a few (about 50 MB at n = 24) instead of ~10 GB."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n == 0:
        return float("nan")
    if n > 24:
        raise ValueError("exact enumeration is limited to n <= 24")
    T, tol, total = abs(float(d.sum())), _tol(d), 1 << n
    shifts, count = np.arange(n, dtype=np.int64)[None, :], 0
    for lo in range(0, total, int(chunk_rows)):
        rows = np.arange(lo, min(lo + int(chunk_rows), total), dtype=np.int64)[:, None]
        s = ((rows >> shifts) & 1).astype(np.float64) * 2.0 - 1.0
        count += int((np.abs(s @ d) >= T - tol).sum())
    return count / total


def t_ci(d, level: float = 0.95) -> tuple[float, float]:
    return t_interval(np.asarray(d, dtype=float), level)


def bootstrap_ci(d, n_boot: int = 20000, level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    return bootstrap_interval(np.asarray(d, dtype=float), n_boot, level, seed)


def paired(a: dict, b: dict) -> dict:
    """Per-seed a - b over seeds present and finite in both (complete pairs only; nothing imputed)."""
    seeds = sorted(set(a) | set(b))
    ok = [s for s in seeds if s in a and s in b and math.isfinite(a[s]) and math.isfinite(b[s])]
    return {"seeds": ok, "d": {s: float(a[s] - b[s]) for s in ok}, "missing_or_failed": [s for s in seeds if s not in ok],
            "n_a_failed": sum(1 for s in a if not math.isfinite(a[s])),
            "n_b_failed": sum(1 for s in b if not math.isfinite(b[s]))}


def interaction(da: dict, db: dict) -> dict:
    """Per-seed d_a - d_b on the seeds both cells share (each d already a complete-pair difference)."""
    return paired(da, db)


def summarize(d, delta: float | None = None, equiv: float | None = None, large: float | None = None,
              flips: int = 1_000_000, seed: int = 12345, n_boot: int = 20000, level: float = 0.95) -> dict:
    """Mean, SD, paired-t and bootstrap CIs, MC sign-flip p (omitted when flips = 0: the CI-only contrasts of
    DESIGN.md section 5), and the equivalence / large-effect readings (on the paired-t CI)."""
    d = np.asarray(list(d.values()) if isinstance(d, dict) else d, dtype=float)
    out = {"n": int(len(d))}
    if len(d) == 0:
        return out
    lo, hi = t_ci(d, level)
    out.update({"mean": float(d.mean()), "median": float(np.median(d)),
                "sd": float(d.std(ddof=1)) if len(d) > 1 else float("nan"), "t_ci": [lo, hi],
                "bootstrap_ci": list(bootstrap_ci(d, n_boot, level)), "n_pos": int((d > 0).sum()),
                "n_neg": int((d < 0).sum()), "ci_excludes_zero": bool(lo > 0 or hi < 0)})
    if flips:
        out["sign_flip"] = sign_flip_mc(d, flips, seed)
    if delta:
        out["delta"] = float(delta)
        out["y_mean_over_delta"] = float(d.mean() / delta)
    for name, m in (("equiv", equiv), ("large", large)):
        if m:
            out[f"ci_inside_pm_{name}"] = bool(-m <= lo and hi <= m)
            out[f"{name}_margin"] = float(m)
    return out


def _ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks (1 = worst), ties averaged; -inf (failed) ranks lowest."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def worst_rank_test(a: dict, b: dict, flips: int = 1_000_000, seed: int = 12345) -> dict:
    """Sensitivity check: every seed run in both arms; a failed run (NaN) takes the worst value (-inf), all runs
    of the cell are ranked together, and the per-seed rank difference is sign-flip tested."""
    seeds = sorted(set(a) & set(b))
    va = np.array([a[s] if math.isfinite(a[s]) else -np.inf for s in seeds], dtype=float)
    vb = np.array([b[s] if math.isfinite(b[s]) else -np.inf for s in seeds], dtype=float)
    r = _ranks(np.concatenate([va, vb]))
    dr = r[:len(seeds)] - r[len(seeds):]
    return {"n": len(seeds), "mean_rank_diff": float(dr.mean()) if len(dr) else float("nan"),
            "failed_a": int(np.isinf(va).sum()), "failed_b": int(np.isinf(vb).sum()),
            "sign_flip": sign_flip_mc(dr, flips, seed)}


def unstable(evals: list[dict], J_random: float, key: str = "undisc_return") -> bool | None:
    """Pre-registered instability: final improvement over J_rand < 1/2 of the best interval-eval improvement
    (None if the run has no final or no interval evaluation; never unstable if it never improved)."""
    fin = [e for e in evals if e["tag"] == "final"]
    itv = [e["learner"][key] for e in evals if e["tag"] == "interval"]
    if not fin or not itv:
        return None
    best = max(itv) - J_random
    return bool(best > 0 and fin[-1]["learner"][key] - J_random < 0.5 * best)


def arm_values(results: Path, rows: list[dict], metric: str = "undisc_auc") -> dict:
    """{cell: {"off" | "on": {seed: value}}} from manifest rows (NaN for runs that did not complete)."""
    from ..followup.analysis import load, summarize as run_summary

    out: dict = {}
    for row in rows:
        rid, np_ = row["run_id"], row["np"]
        s = run_summary(load(Path(results) / "runs" / rid))
        out.setdefault(np_["cell"], {}).setdefault(np_["arm"], {})[int(row["spec"]["seed"])] = float(s.get(metric, float("nan")))
    return out
