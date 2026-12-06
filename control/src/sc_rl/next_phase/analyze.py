"""Stage 1 analysis of the next phase, as pre-registered (DESIGN.md section 5; preregistration.json).

Everything the analysis needs is read from the frozen files, never from the live matrix: the cell table (labels,
seeds), the families F1 / F2 / F3 and the practical contrasts (preregistration `families`), the equivalence and
large-effect margins and delta (`endpoints`, `reference`), and the test / interval parameters (`analysis`).  This
file and everything it calls for numbers are hashed at freeze (sc_rl.next_phase.freeze.ANALYSIS_CODE), so an edit
after the freeze is reported as a deviation.

Per cell: d = AUC(SC-on) - AUC(SC-off) per seed on complete pairs (undiscounted stochastic-policy eval-return AUC
over env steps / N, sc_rl.followup.analysis.summarize).  A run counts only if its manifest records the frozen
training-code hash and its frozen config hash (run_audit); a run that fails the audit is listed and excluded, never
imputed.  Per-arm failure counts are reported (numerical_failure / error / budget_censored, unfinished, audit-
invalid).

* F1 / F3: two-sided Monte Carlo sign-flip on mean d (B and rng seed from the preregistration), Holm within the
  family over its confirmatory members (frozen family size: a member without an evaluable test counts as p = 1);
  95 % paired-t CI (the CI the equivalence and large-effect readings use)
  and a percentile bootstrap CI.  Reading per test: "significant" iff Holm-adjusted p < 1 - ci_level, direction
  = sign of mean d; "equivalent" iff the paired-t CI lies inside +-equiv (F1; Hopper also +-large).
* F2: per seed d(a) - d(b) on the seeds both cells share (the frozen seed list); tests and Holm as above.
* Simple effects of exploratory cells, excluded interactions and the practical contrasts: CIs only (no test).
* Sensitivity (confirmatory F1 / F3 cells): rank test with every terminal-but-failed run at the worst rank, on the
  seeds where both arms are terminal and audit-valid (sc_rl.next_phase.stats.worst_rank_test).
* Secondary endpoints per cell, CI only: paired d of disc_auc, final_return (100 episodes), return_at_50pct,
  det_final_return; the instability rate per arm and the paired difference of the instability indicator.
* Dose-response (descriptive): x = signed sqrt of the SC-off arm's pooled S from <results>/diagnostics/
  drift_cells.json (the `drift` command in manifest mode with the preregistered checkpoints and seeds per cell),
  y = mean d / delta_task; Spearman rho of (x, y) and of (x, |y|) (the prediction is that |y| grows with x) over
  all cells with finite x and y, plus each cell's same-batch variance ratio sum noise_var(SC) / sum noise_var(off).

A run of `analyze` before every frozen run is terminal is labelled interim; the confirmatory reading is the one on
the complete set.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from ..followup.analysis import load, summarize as run_summary
from ..utils import read_json
from . import stats as ST

TERMINAL = ("complete", "numerical_failure", "error", "budget_censored")
SECONDARY = ("disc_auc", "final_return", "return_at_50pct", "det_final_return")


def _num(v) -> float:
    """A float from JSON (write_json stores non-finite floats as the strings "nan", "inf", "-inf")."""
    if isinstance(v, str):
        return float(v)
    return float("nan") if v is None else float(v)


def run_audit(results: Path, pre: dict, rows: list[dict]) -> dict:
    """Every frozen run that has a manifest: recorded training-code hash vs the preregistration's, recorded config
    hash vs its frozen manifest row.  A mismatch means the run did not get the preregistered treatment."""
    code, cfg, n = [], [], 0
    for r in rows:
        mf = Path(results) / "runs" / r["run_id"] / "manifest.json"
        if not mf.exists():
            continue
        m = read_json(mf)
        n += 1
        if m.get("code_hash") != pre["code_hash"]:
            code.append({"run_id": r["run_id"], "code_hash": m.get("code_hash")})
        if m.get("config_hash") != r["config_hash"]:
            cfg.append({"run_id": r["run_id"], "config_hash": m.get("config_hash")})
    return {"checked": n, "frozen_code_hash": pre["code_hash"], "code_hash_mismatch": code,
            "config_hash_mismatch": cfg}


def collect(results: Path, pre: dict, rows: list[dict], invalid: set[str]) -> dict:
    """{cell: {arm: {seed: {"state", metrics..., "unstable"}}}}; metrics NaN unless the run completed and is
    audit-valid."""
    out: dict = {}
    for row in rows:
        rid, meta = row["run_id"], row["np"]
        task = row["spec"]["task"]
        run = load(Path(results) / "runs" / rid)
        st = run["status"] if run["status"] != "missing" else None
        v = {"run_id": rid, "state": st or "not_started", "audit_invalid": rid in invalid}
        if st == "complete" and rid not in invalid:
            s = run_summary(run)
            v.update({k: float(s.get(k, float("nan"))) for k in ("undisc_auc", *SECONDARY)})
            v["unstable"] = ST.unstable(run["evals"], float(pre["reference"][task]["J_random"]))
        else:
            v.update({k: float("nan") for k in ("undisc_auc", *SECONDARY)})
            v["unstable"] = None
        out.setdefault(meta["cell"], {}).setdefault(meta["arm"], {})[int(row["spec"]["seed"])] = v
    return out


def metric(arm: dict, key: str = "undisc_auc") -> dict:
    return {s: v[key] for s, v in arm.items()}


def arm_counts(arm: dict) -> dict:
    c = {"planned": len(arm), "complete_valid": 0, "failed": 0, "unfinished": 0, "audit_invalid": 0}
    for v in arm.values():
        if v["audit_invalid"]:
            c["audit_invalid"] += 1
        elif v["state"] == "complete":
            c["complete_valid"] += 1
        elif v["state"] in TERMINAL:
            c["failed"] += 1
        else:
            c["unfinished"] += 1
    return c


def _terminal_valid(arm: dict) -> dict:
    """Seeds whose run is terminal and audit-valid -> primary value (NaN for a failed run: worst rank)."""
    return {s: v["undisc_auc"] for s, v in arm.items() if v["state"] in TERMINAL and not v["audit_invalid"]}


def spearman(x, y) -> dict:
    from scipy import stats

    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3:
        return {"n": int(len(x)), "rho": float("nan"), "p": float("nan")}
    r = stats.spearmanr(x, y)
    return {"n": int(len(x)), "rho": float(r.statistic), "p": float(r.pvalue)}


def analyze(roots, pre: dict, drift: dict | None, problems: list[str]) -> dict:
    """The section 5 analysis on the frozen manifest under `roots` (problems: integrity findings of the caller,
    recorded as deviations)."""
    an = pre["analysis"]
    level = float(an["ci_level"])
    alpha = 1.0 - level
    flips, fseed = int(an["signflip"]["flips"]), int(an["signflip"]["seed"])
    n_boot = int(an["bootstrap_resamples"])
    eq = pre["endpoints"]["equivalence"]
    rows = read_json(roots.manifest)["runs"]
    audit = run_audit(roots.results, pre, rows)
    invalid = {x["run_id"] for x in audit["code_hash_mismatch"] + audit["config_hash_mismatch"]}
    vals = collect(roots.results, pre, rows, invalid)
    cells = {c["cell"]: c for c in pre["cells"]}
    fam = pre["families"]
    states = [v["state"] for c in vals.values() for a in c.values() for v in a.values()]
    n_term = sum(s in TERMINAL for s in states)

    def summ(d: dict, task: str | None, test: bool) -> dict:
        m = eq.get(task, {}) if task else {}
        delta = float(pre["reference"][task]["delta"]) if task else None
        return ST.summarize(d, delta=delta, equiv=m.get("equiv"), large=m.get("large"),
                            flips=flips if test else 0, seed=fseed, n_boot=n_boot, level=level)

    # simple effects of every cell
    simple, d_of = {}, {}
    for cid, c in cells.items():
        on, off = vals.get(cid, {}).get("on", {}), vals.get(cid, {}).get("off", {})
        pr = ST.paired(metric(on), metric(off))
        d_of[cid] = pr["d"]
        test = c["label"] == "confirmatory" and c.get("family") in ("F1", "F3")
        simple[cid] = {"label": c["label"], "family": c.get("family"), "reasons": c.get("reasons", []),
                       "task": c["task"], "n_planned_seeds": len(c["seeds"]),
                       "counts": {"on": arm_counts(on), "off": arm_counts(off)},
                       "pairs_missing_or_failed": pr["missing_or_failed"],
                       "primary": summ(pr["d"], c["task"], test), "test": test,
                       "d_by_seed": {str(s): x for s, x in pr["d"].items()}}
        if test:
            simple[cid]["sensitivity_worst_rank"] = ST.worst_rank_test(_terminal_valid(on), _terminal_valid(off),
                                                                        flips, fseed)
        sec = {}
        for k in SECONDARY:
            sec[k] = summ(ST.paired(metric(on, k), metric(off, k))["d"], None, False)
        ua = {a: [v["unstable"] for v in arm.values() if v["unstable"] is not None] for a, arm in (("on", on),
                                                                                                 ("off", off))}
        sec["unstable_rate"] = {a: {"n": len(x), "rate": float(np.mean(x)) if x else float("nan")} for a, x in ua.items()}
        ind = lambda arm: {s: float(v["unstable"]) if v["unstable"] is not None else float("nan")  # noqa: E731
                           for s, v in arm.items()}
        sec["unstable_paired_diff"] = summ(ST.paired(ind(on), ind(off))["d"], None, False)
        simple[cid]["secondary"] = sec

    def holm_family(members: list[str], res: dict) -> dict:
        """Holm over the frozen family size: a member without an evaluable test enters as p = 1 (conservative;
        sc_rl.analysis.holm would drop it and shrink the family) and reports p_holm = NaN."""
        ps = {m: _num(res[m]["primary"]["sign_flip"]["p"]) if "sign_flip" in res[m]["primary"] else float("nan")
              for m in members}
        adj = ST.holm({m: p if math.isfinite(p) else 1.0 for m, p in ps.items()}) if ps else {}
        out = {"members": members, "holm_size": len(members), "tests": {}}
        for m in members:
            p = res[m]["primary"]
            r = {"p": ps[m], "p_holm": adj[m] if math.isfinite(ps[m]) else float("nan"),
                 "mean": p.get("mean", float("nan")),
                 "t_ci": p.get("t_ci"), "bootstrap_ci": p.get("bootstrap_ci"), "n": p["n"]}
            r["significant"] = bool(math.isfinite(r["p_holm"]) and r["p_holm"] < alpha)
            r["direction"] = ("positive" if r["mean"] > 0 else "negative" if r["mean"] < 0 else "zero") \
                if math.isfinite(r["mean"]) else None
            for k in ("ci_inside_pm_equiv", "ci_inside_pm_large", "equiv_margin", "large_margin", "y_mean_over_delta"):
                if k in p:
                    r[k] = p[k]
            out["tests"][m] = r
        return out

    F1 = holm_family(list(fam["F1"]["members"]), simple)
    F3 = holm_family(list(fam["F3"]["members"]), simple)
    # F2 interactions (and the excluded ones, CI only)
    inter = {}
    for e, conf in [(e, True) for e in fam["F2"]["members"]] + [(e, False) for e in fam["F2"].get("excluded", [])]:
        key = f"d({e['a']}) - d({e['b']})"
        keep = set(e["seeds"])
        da = {s: x for s, x in d_of.get(e["a"], {}).items() if s in keep}
        db = {s: x for s, x in d_of.get(e["b"], {}).items() if s in keep}
        it = ST.interaction(da, db)
        inter[key] = {"task": e["task"], "a": e["a"], "b": e["b"], "confirmatory": conf,
                      "n_shared_seeds": len(keep), "missing": it["missing_or_failed"],
                      "primary": summ(it["d"], e["task"], conf),
                      **({} if conf else {"excluded_because": e.get("excluded_because")})}
    F2 = holm_family([f"d({e['a']}) - d({e['b']})" for e in fam["F2"]["members"]], inter)
    # practical contrasts: arm a - arm b on shared seeds, CI only
    prac = []
    for p in fam["practical"]:
        a, b = p["a"], p["b"]
        va = metric(vals.get(a["cell"], {}).get(a["arm"], {}))
        vb = metric(vals.get(b["cell"], {}).get(b["arm"], {}))
        pr = ST.paired(va, vb)
        prac.append({"task": p["task"], "a": a, "b": b, "contrast": f"{a['cell']}[{a['arm']}] - {b['cell']}[{b['arm']}]",
                     "primary": summ(pr["d"], p["task"], False), "missing_or_failed": pr["missing_or_failed"]})
    # dose-response
    dose: dict = {"status": "pending: run `run_next.py drift` (manifest mode) first", "cells": {}}
    if drift is not None:
        pts = {}
        for cid, s in simple.items():
            dc = drift.get("cells", {}).get(cid, {})
            x = _num(dc.get("off", {}).get("x_signed_sqrt_S", float("nan")))
            y = _num(s["primary"].get("y_mean_over_delta", float("nan")))
            pts[cid] = {"x": x, "y": y, "label": s["label"],
                        "S_off": _num(dc.get("off", {}).get("S", float("nan"))),
                        "noise_var_ratio_sc_over_base": {a: _num(dc.get(a, {}).get("noise_var_ratio_sc_over_base",
                                                                                   float("nan"))) for a in ("off", "on")},
                        "n_checkpoints_off": dc.get("off", {}).get("n_checkpoints", 0)}
        ok = [v for v in pts.values() if math.isfinite(v["x"]) and math.isfinite(v["y"])]
        dose = {"status": "ok", "cells": pts, "spearman_x_y": spearman([v["x"] for v in ok], [v["y"] for v in ok]),
                "spearman_x_abs_y": spearman([v["x"] for v in ok], [abs(v["y"]) for v in ok]),
                "drift_file": drift.get("_path"), "drift_computed_utc": drift.get("computed_utc")}
    return {"schema": "np_stage1_analysis_v1", "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "preregistration_frozen_utc": pre.get("frozen_utc"), "as_preregistered": not problems,
            "deviations": problems, "interim": n_term < len(states),
            "runs": {"frozen": len(states), "terminal": n_term}, "audit": audit,
            "rules": {"alpha": alpha, "ci_level": level, "flips": flips, "signflip_seed": fseed,
                      "bootstrap_resamples": n_boot, "significant": "Holm-adjusted MC sign-flip p < alpha",
                      "equivalence": "paired-t CI inside +-margin", "endpoints": pre["endpoints"]},
            "F1": F1, "F2": F2, "F3": F3, "interactions": inter, "simple_effects": simple, "practical": prac,
            "dose_response": dose}


def drift_provenance_problems(drift: dict, pre: dict) -> list[str]:
    """The dose-response x is the preregistered one only if the drift file was computed in manifest mode, on the
    preregistered checkpoints and seeds per cell, by the frozen analysis code."""
    dr = pre["endpoints"]["dose_response"]
    errs = []
    if drift.get("mode") != "manifest":
        errs.append(f"drift file mode {drift.get('mode')!r}, preregistered x needs mode 'manifest'")
    if list(drift.get("names", [])) != list(dr["checkpoints"]):
        errs.append(f"drift checkpoints {drift.get('names')} != preregistered {dr['checkpoints']}")
    if int(drift.get("seeds_per_cell", -1)) != int(dr["seeds_per_cell"]):
        errs.append(f"drift seeds per cell {drift.get('seeds_per_cell')} != preregistered {dr['seeds_per_cell']}")
    frozen = pre.get("analysis_code") or {}
    if drift.get("analysis_code") != frozen:
        errs.append("drift file was computed with analysis code other than the frozen one")
    return errs
