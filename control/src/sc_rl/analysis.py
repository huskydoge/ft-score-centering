"""Learning-curve metrics and paired statistics from raw run files (PROPOSAL.md 10.2-10.3)."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np

from .utils import read_json, read_jsonl


def load_run(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    out = {"run_id": run_dir.name, "dir": str(run_dir)}
    st = run_dir / "status.json"
    out["status"] = read_json(st)["state"] if st.exists() else "missing"
    man = run_dir / "manifest.json"
    out["manifest"] = read_json(man) if man.exists() else None
    ev = run_dir / "eval.jsonl"
    out["evals"] = read_jsonl(ev) if ev.exists() else []
    mt = run_dir / "metrics.jsonl"
    out["metrics"] = read_jsonl(mt) if mt.exists() else []
    return out


def curve(evals: list[dict], who: str = "learner", key: str = "disc_return") -> tuple[np.ndarray, np.ndarray]:
    """(env_steps, value) of the AUC evaluation points (step0, interval, final_batch)."""
    pts = [(e["env_steps"], e[who][key]) for e in evals if e["tag"] != "final_precision" and who in e]
    if not pts:
        return np.zeros(0), np.zeros(0)
    x, y = map(np.asarray, zip(*pts))
    return x.astype(float), y.astype(float)


def auc(x: np.ndarray, y: np.ndarray, endpoint: float) -> float:
    """Trapezoidal integral of the linear interpolant on [0, endpoint], divided by endpoint.

    Returns NaN when the curve does not reach the frozen endpoint (no extrapolation)."""
    if len(x) == 0 or x[0] > 0 or x[-1] < endpoint:
        return float("nan")
    xs = np.concatenate([x[x < endpoint], [endpoint]])
    ys = np.interp(xs, x, y)
    return float(np.trapezoid(ys, xs) / endpoint)


def run_summary(run: dict, endpoint: float) -> dict:
    x, y = curve(run["evals"])
    xu, yu = curve(run["evals"], key="undisc_return")
    fin = [e for e in run["evals"] if e["tag"] == "final_precision"]
    complete = run["status"] == "complete"
    s = {"run_id": run["run_id"], "status": run["status"],
         "disc_auc": auc(x, y, endpoint) if complete else float("nan"),
         "undisc_auc": auc(xu, yu, endpoint) if complete else float("nan"),
         "final5_disc": float(np.mean(y[-5:])) if complete and len(y) >= 5 else float("nan"),
         "final_precision_disc": fin[-1]["learner"]["disc_return"] if fin and complete else float("nan"),
         "final_precision_success": fin[-1]["learner"].get("success_rate") if fin and complete else float("nan"),
         "eval_steps_x": x.tolist(), "eval_disc_y": y.tolist()}
    xs, ys = curve(run["evals"], who="sampler")
    if len(xs):
        s["sampler_disc_auc"] = auc(xs, ys, endpoint) if complete else float("nan")
    return s


def degradation_events(y: np.ndarray, scale: float, drop: float = 0.2, consecutive: int = 3) -> int:
    """Count events: `consecutive` evals each at least drop*scale below the running peak."""
    if scale <= 0 or len(y) == 0:
        return 0
    peak, run, events = -np.inf, 0, 0
    for v in y:
        peak = max(peak, v)
        if (peak - v) >= drop * scale:
            run += 1
            if run == consecutive:
                events += 1
        else:
            run = 0
    return events


# ----------------------------------------------------------------------------
# Paired statistics
# ----------------------------------------------------------------------------


def sign_flip_pvalue(d: np.ndarray) -> float:
    """Exact two-sided sign-flip randomization test on the mean paired difference."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n == 0:
        return float("nan")
    obs = abs(d.mean())
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    stats = np.abs((signs * d).mean(1))
    return float(np.mean(stats >= obs - 1e-12))


def t_interval(d: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    from scipy import stats

    d = np.asarray(d, dtype=float)
    n = len(d)
    if n < 2:
        return float("nan"), float("nan")
    se = d.std(ddof=1) / math.sqrt(n)
    q = stats.t.ppf(0.5 + level / 2, n - 1)
    return float(d.mean() - q * se), float(d.mean() + q * se)


def bootstrap_interval(d: np.ndarray, n_boot: int = 20000, level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    d = np.asarray(d, dtype=float)
    if len(d) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return float(np.quantile(means, 0.5 - level / 2)), float(np.quantile(means, 0.5 + level / 2))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    keys = [k for k, v in pvals.items() if not math.isnan(v)]
    order = sorted(keys, key=lambda k: pvals[k])
    m = len(order)
    adj, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        adj[k] = running
    for k, v in pvals.items():
        adj.setdefault(k, float("nan"))
    return adj


def paired_effect(a: dict[int, float], b: dict[int, float], threshold: float | None, n_boot: int = 20000) -> dict:
    """Effect of a minus b over seeds present and finite in both. Reports missing pairs explicitly."""
    seeds = sorted(set(a) | set(b))
    pairs = [s for s in seeds if s in a and s in b and math.isfinite(a[s]) and math.isfinite(b[s])]
    d = np.array([a[s] - b[s] for s in pairs])
    out = {"n_pairs": len(pairs), "seeds": pairs, "missing_or_failed": [s for s in seeds if s not in pairs],
           "differences": d.tolist()}
    if len(d) == 0:
        return out
    lo, hi = t_interval(d)
    blo, bhi = bootstrap_interval(d, n_boot)
    out.update({"mean_diff": float(d.mean()), "median_diff": float(np.median(d)), "t_ci95": [lo, hi],
                "bootstrap_ci95": [blo, bhi], "sign_flip_p": sign_flip_pvalue(d),
                "n_positive": int((d > 0).sum()), "n_negative": int((d < 0).sum())})
    mean = float(d.mean())
    # directional evidence (a minus b > 0 is an improvement of a over b); never fold harm into "exceeds"
    out["direction"] = "improvement" if mean > 0 else ("harm" if mean < 0 else "none")
    out["improvement_ci_excludes_zero"] = bool(lo > 0)
    out["harm_ci_excludes_zero"] = bool(hi < 0)
    if threshold is not None and math.isfinite(threshold) and threshold > 0:
        out["threshold"] = threshold
        out["improvement_point_ge_threshold"] = bool(mean >= threshold)
        out["improvement_lower_bound_ge_threshold"] = bool(lo >= threshold)
        out["harm_point_ge_threshold"] = bool(mean <= -threshold)
        out["harm_upper_bound_le_minus_threshold"] = bool(hi <= -threshold)
    else:
        out["threshold_note"] = "no valid meaningful-effect threshold (gap missing or not positive)"
    return out


def evidence_statement(e: dict) -> str:
    """Three separately stated evidence levels (PROPOSAL 10.3), with the direction named."""
    if not e.get("n_pairs"):
        return "无完整配对"
    if e.get("n_pairs", 0) < 2:
        return "少于两对：无区间"
    lo, hi = e["t_ci95"]
    if e["improvement_ci_excludes_zero"]:
        parts = ["改善：95% 区间排除零"]
        key_p, key_b = "improvement_point_ge_threshold", "improvement_lower_bound_ge_threshold"
        side = "区间下界"
    elif e["harm_ci_excludes_zero"]:
        parts = ["有害：95% 区间排除零"]
        key_p, key_b = "harm_point_ge_threshold", "harm_upper_bound_le_minus_threshold"
        side = "区间上界"
    else:
        parts = [f"区间含零（点估计 {e['mean_diff']:+.3g}）"]
        if "threshold" in e:  # level 2 is still stated separately (PROPOSAL 10.3)
            if e["improvement_point_ge_threshold"]:
                parts.append("点估计达到改善方向的实际意义门槛")
            elif e["harm_point_ge_threshold"]:
                parts.append("点估计达到有害方向的实际意义门槛")
            else:
                parts.append("点估计未达到实际意义门槛")
        return "；".join(parts)
    if "threshold" in e:
        parts.append("点估计" + ("达到" if e[key_p] else "低于") + "实际意义门槛")
        parts.append(f"{side}" + ("也达到" if e[key_b] else "未达到") + "实际意义门槛")
    else:
        parts.append("无有效实际意义门槛")
    return "；".join(parts)


def leave_one_out(a: dict[int, float], b: dict[int, float]) -> dict:
    """Sensitivity of the paired mean and sign-flip p to dropping any single seed."""
    seeds = [s for s in sorted(set(a) & set(b)) if math.isfinite(a[s]) and math.isfinite(b[s])]
    d = {s: a[s] - b[s] for s in seeds}
    if len(d) < 3:
        return {}
    means, ps = {}, {}
    for s in seeds:
        rest = np.array([v for k, v in d.items() if k != s])
        means[s], ps[s] = float(rest.mean()), sign_flip_pvalue(rest)
    return {"median_diff": float(np.median(list(d.values()))), "loo_mean_min": min(means.values()),
            "loo_mean_max": max(means.values()), "loo_p_min": min(ps.values()), "loo_p_max": max(ps.values()),
            "loo_p_min_seed": min(ps, key=ps.get)}
