"""Follow-up analysis from raw run files: AUC over actual evaluation steps, finals, paired effects."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..analysis import bootstrap_interval, holm, leave_one_out, sign_flip_pvalue, t_interval  # noqa: F401
from ..utils import read_json, read_jsonl


def load(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    st = read_json(run_dir / "status.json") if (run_dir / "status.json").exists() else {"state": "missing"}
    man = read_json(run_dir / "manifest.json") if (run_dir / "manifest.json").exists() else None
    ev = read_jsonl(run_dir / "eval.jsonl") if (run_dir / "eval.jsonl").exists() else []
    return {"run_id": run_dir.name, "status": st.get("state"), "status_full": st, "manifest": man, "evals": ev,
            "dir": run_dir}


def curve(evals: list[dict], key: str = "undisc_return", who: str = "learner") -> tuple[np.ndarray, np.ndarray]:
    pts = [(e["env_steps"], e[who][key]) for e in evals if who in e and key in e[who]]
    if not pts:
        return np.zeros(0), np.zeros(0)
    x, y = map(np.asarray, zip(*pts))
    return x.astype(float), y.astype(float)


def auc(x: np.ndarray, y: np.ndarray, N: float) -> float:
    """Trapezoid of the linear interpolant on [0, N] at the ACTUAL eval steps, / N; NaN without step 0 or
    without an evaluation at or beyond N (no extrapolation)."""
    if len(x) == 0 or x[0] > 0 or x[-1] < N:
        return float("nan")
    xs = np.concatenate([x[x < N], [N]])
    return float(np.trapezoid(np.interp(xs, x, y), xs) / N)


def value_at(x: np.ndarray, y: np.ndarray, s: float) -> float:
    if len(x) == 0 or s < x[0] or s > x[-1]:
        return float("nan")
    return float(np.interp(s, x, y))


def summarize(run: dict) -> dict:
    man = run["manifest"] or {}
    cfg = man.get("config", {})
    N = float(cfg.get("nominal_steps", float("nan")))
    ok = run["status"] == "complete"
    out = {"run_id": run["run_id"], "status": run["status"], "N": N}
    for key, name in (("undisc_return", "undisc_auc"), ("disc_return", "disc_auc")):
        x, y = curve(run["evals"], key)
        out[name] = auc(x, y, N) if ok else float("nan")
        if key == "undisc_return":
            out["x"], out["y"] = x.tolist(), y.tolist()
            out["return_at_10pct"] = value_at(x, y, 0.1 * N) if ok else float("nan")
            out["return_at_50pct"] = value_at(x, y, 0.5 * N) if ok else float("nan")
    fin = [e for e in run["evals"] if e["tag"] == "final"]
    out["final_return"] = fin[-1]["learner"]["undisc_return"] if fin and ok else float("nan")
    out["final_disc_return"] = fin[-1]["learner"]["disc_return"] if fin and ok else float("nan")
    out["det_final_return"] = fin[-1]["deterministic"]["undisc_return"] if fin and ok and "deterministic" in fin[-1] \
        else float("nan")
    for k in ("landed_rate", "crashed_rate", "timeout_rate", "survived_full_horizon_rate", "x_displacement_mean",
              "mean_length", "exact_success", "sampled_success", "success_rate"):
        if fin and ok and k in fin[-1]["learner"]:
            out[f"final_{k}"] = fin[-1]["learner"][k]
    return out


def paired(a: dict, b: dict, delta: float | None, n_boot: int = 20000) -> dict:
    """Effect a - b over seeds finite in both; failures listed, never imputed."""
    seeds = sorted(set(a) | set(b))
    pairs = [s for s in seeds if s in a and s in b and math.isfinite(a[s]) and math.isfinite(b[s])]
    d = np.array([a[s] - b[s] for s in pairs])
    out = {"n_pairs": len(pairs), "seeds": pairs, "missing_or_failed": [s for s in seeds if s not in pairs],
           "differences": dict(zip(pairs, d.tolist()))}
    if len(d) == 0:
        return out
    lo, hi = t_interval(d)
    blo, bhi = bootstrap_interval(d, n_boot)
    out.update({"mean": float(d.mean()), "median": float(np.median(d)), "t_ci95": [lo, hi],
                "bootstrap_ci95": [blo, bhi], "sign_flip_p": sign_flip_pvalue(d), "n_pos": int((d > 0).sum()),
                "n_neg": int((d < 0).sum()), "sd": float(d.std(ddof=1)) if len(d) > 1 else float("nan")})
    if delta is not None and math.isfinite(delta) and delta > 0:
        out["delta"] = delta
        out["point_exceeds_delta"] = bool(abs(d.mean()) >= delta)
        out["ci_excludes_zero"] = bool(lo > 0 or hi < 0)
        out["ci_bound_beyond_delta"] = bool(lo >= delta or hi <= -delta)
        out["ci_inside_equivalence"] = bool(-delta <= lo and hi <= delta)
    return out


def verdict_cn(e: dict) -> str:
    """Pre-registered evidence levels (proposal 9): point vs delta, CI excludes 0, CI bound beyond delta,
    equivalence only if the whole CI lies inside [-delta, +delta]."""
    if not e.get("n_pairs"):
        return "无完整配对"
    if e["n_pairs"] < 2:
        return "少于两对，无区间"
    lo, hi = e["t_ci95"]
    dirn = "改善" if e["mean"] > 0 else "变差"
    parts = [f"点估计 {e['mean']:+.3g}（{dirn}）"]
    if "delta" not in e:
        parts.append("无有效实际意义门槛 δ")
        parts.append("95% 区间" + ("排除零" if (lo > 0 or hi < 0) else "含零"))
        return "；".join(parts)
    parts.append(("达到" if e["point_exceeds_delta"] else "未达到") + f" δ={e['delta']:.3g}")
    parts.append("95% 区间" + ("排除零" if e["ci_excludes_zero"] else "含零"))
    if e["ci_bound_beyond_delta"]:
        parts.append("区间界也越过 δ")
    if e["ci_inside_equivalence"]:
        parts.append("整个区间落在 [-δ, +δ] 内：实际效应可忽略")
    elif not e["ci_excludes_zero"]:
        parts.append("区间超出 [-δ, +δ]：不能称为等价")
    return "；".join(parts)
