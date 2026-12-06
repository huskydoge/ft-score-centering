"""NP report builder: figures and mechanical tables from the Stage 1 analysis outputs (no prose conclusions).

Inputs (only the analysis JSON is required; a missing or unreadable optional input -- not JSON, or not a JSON
object -- is treated as absent and skips its section with a one-line note):

* the `run_next.py analyze` output (schema np_stage1_analysis_v1; default <results>/analysis/stage1.json),
* <configs>/gates.json, <configs>/preregistration.json, <configs>/run_manifest.json,
* the `run_next.py drift` output (<results>/diagnostics/drift_cells.json),
* a direction summary and a persistence summary (Stage 2; read defensively: a per-cell dict of named scalars with
  optional _se / _lo / _hi suffixes, nested dicts flattened with "/"),
* the run directories under <results>/runs (eval.jsonl for learning curves, resources/session_*.json for
  CPU-hours, status.json for run states).

Numbers in the gate, F1 / F2 / F3, practical, exploratory, secondary, failure and dose-response tables are copied
from the input JSON files unchanged; nothing is re-tested.  The only quantities computed here are the learning-
curve means and SEs, resource sums, run-state counts, and unit conversions for plotting (CI / delta).  The F1 / F2
/ F3 tables print F_DIGITS (6) significant digits, the analysis' `significant` flag as its own column, and per task
delta and the +- margins the readings use (analysis rules.endpoints.equivalence).

Stage 1 learning curves use, per cell, exactly the seeds of the analysis' simple effect (d_by_seed: the complete,
audit-valid pairs with a finite AUC when the analysis ran), dropping a pair from both arms if a run has no eval curve
or another schedule; they are not drawn from an interim analysis unless allow_interim_curves is set.  Every figure
drawn from an interim analysis carries an INTERIM banner; exploratory cells are hollow / greyed and tagged.

Mechanical readings (DESIGN.md section 5 / the analysis `rules`), per confirmatory test:
  "benefit" / "harm"   the analysis' `significant` flag (Holm-adjusted MC sign-flip p < alpha) with the sign of mean
                       d (F2: "positive" / "negative" = sign of d(a) - d(b))
  "equivalent (CI within +-delta)"            the analysis' `ci_inside_pm_equiv`
  "large effect excluded (CI within +-2delta)" the analysis' `ci_inside_pm_large` (only where the preregistration
                       defines a large margin, i.e. Hopper), listed only when equivalence does not already hold
  "inconclusive"       none of the above.
CI-only rows (exploratory cells, excluded interactions, practical contrasts, secondary endpoints) get CI flags
("CI > 0", "CI < 0", "CI within +-delta", ...), never benefit / harm.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from ...followup.analysis import curve as fu_curve
from ...harness import run_resource_totals
from ...utils import read_json, read_jsonl, sha256_file, write_json

__all__ = ["num", "fmt", "fmt_ci", "load_inputs", "confirmatory_reading", "ci_flags", "gates_tables", "family_rows",
           "ci_only_rows", "practical_rows", "secondary_rows", "failure_rows", "dose_table", "drift_rows",
           "cell_metrics", "resources_table", "run_curve", "mean_se_curve", "stage1_curve_groups",
           "pilot_curve_groups", "curves_data", "paired_mean_se_curves", "stage1_curves_data", "margins",
           "margins_md", "interim_text", "cell_tag", "build_pilot_curves", "fig_forest", "fig_contrasts", "fig_curves",
           "fig_dose", "fig_metric_bars", "render_markdown", "build_report"]

SCHEMA = "np_report_v1"
DPI = 150
ARMS = ("off", "on")
SECONDARY = ("disc_auc", "final_return", "return_at_50pct", "det_final_return")
TASK_ORDER = ("lunar", "hopper")

# reference palette (dataviz skill, light surface): categorical slots 1-3, ink, hairlines, neutral bands
C_BLUE, C_ORANGE, C_AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
BAND_EQ, BAND_LARGE = "#d9d8d1", "#efeee9"
ARM_COLOR = {"off": C_BLUE, "on": C_ORANGE}
ARM_NAME = {"off": "SC-off", "on": "SC-on"}
TASK_COLOR = {"lunar": C_BLUE, "hopper": C_ORANGE}
# metrics plotted first (regexes, in order): cos(E c, gJ) and the normalised gain difference of
# sc_rl.next_phase.stage2.direction; the correction-correction persistence, accumulation factor and r_accum of
# sc_rl.next_phase.stage2.persistence; generic fallbacks for other layouts
PREFER_DIRECTION = (r"^cos\.c\.gJ$", r"^gainn\.diff\.gJ$", r"cos[._]?E?c[._]gJ", r"gain.*diff", r"^cos", r"gain")
PREFER_PERSISTENCE = (r"/all/corr$", r"af_corr$", r"r_accum$", r"/all/corr_base$", r"persist", r"rho", r"corr")
MD_METRIC_ROWS = 600
F_DIGITS = 6        # significant digits of the confirmatory F1 / F2 / F3 tables and the margins (other tables: 4)


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------


def num(v) -> float:
    """A float from JSON (write_json stores non-finite floats as "nan" / "inf" / "-inf"; None -> NaN)."""
    if v is None or isinstance(v, bool):
        return float("nan")
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return float("nan")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def finite(v) -> bool:
    return math.isfinite(num(v))


def fmt(v, digits: int = 4) -> str:
    """The one number format of the tables (also used by the tests to locate numbers in report_tables.md)."""
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return str(v)
    x = num(v)
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return f"{x:.{digits}g}"


def fmt_ci(ci, digits: int = 4) -> str:
    if not ci or len(ci) != 2:
        return "n/a"
    return f"[{fmt(ci[0], digits)}, {fmt(ci[1], digits)}]"


def _d(v) -> dict:
    """v if it is a dict, else {} (defensive reads of optional inputs)."""
    return v if isinstance(v, dict) else {}


def _ci(v) -> list[float] | None:
    return [num(v[0]), num(v[1])] if isinstance(v, (list, tuple)) and len(v) == 2 else None


def _md_escape(s) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def md_table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(_md_escape(h) for h in header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        out.append("| " + " | ".join(_md_escape(c) for c in r) + " |")
    return out


def _load(path) -> tuple[dict | None, str | None]:
    """(object, error) of an optional JSON input: (None, None) when not given or absent; (None, "<why>") when the
    file exists but is not readable JSON or not a JSON object (the input is then treated as absent)."""
    if path is None:
        return None, None
    p = Path(path)
    if not p.exists():
        return None, None
    try:
        obj = read_json(p)
    except (ValueError, OSError) as e:          # JSONDecodeError and UnicodeDecodeError are ValueErrors
        return None, f"{type(e).__name__}: {e}"
    if not isinstance(obj, dict):
        return None, f"not a JSON object ({type(obj).__name__})"
    return obj, None


def short_cell(cell: str) -> str:
    """lunar.tis_gae.L16.c1.N -> tis_gae L16 c1 N (task shown by the panel); a dot between digits (c1.5) stays."""
    parts = split_id(cell)
    return " ".join(parts[1:]) if len(parts) > 1 else cell


def split_id(cell: str) -> list[str]:
    return re.split(r"(?<!\d)\.|\.(?!\d)", cell)


def task_of(cell: str, an: dict | None = None) -> str:
    if an:
        s = an.get("simple_effects", {}).get(cell)
        if s and s.get("task"):
            return s["task"]
    return cell.split(".")[0]


# ----------------------------------------------------------------------------
# inputs
# ----------------------------------------------------------------------------


def load_inputs(analysis, configs_root=None, results_root=None, drift=None, direction=None,
                persistence=None) -> dict:
    """Read every input that exists.  `analysis` is required (an unreadable analysis JSON raises); the rest may be
    None, missing or unreadable (then treated as absent, the reason in provenance[k]["error"])."""
    ap = Path(analysis)
    if not ap.exists():
        raise FileNotFoundError(f"analysis JSON {ap} does not exist")
    cr = Path(configs_root) if configs_root else None
    rr = Path(results_root) if results_root else None
    paths = {"analysis": ap,
             "gates": cr / "gates.json" if cr else None,
             "preregistration": cr / "preregistration.json" if cr else None,
             "run_manifest": cr / "run_manifest.json" if cr else None,
             "drift": Path(drift) if drift else None,
             "direction": Path(direction) if direction else None,
             "persistence": Path(persistence) if persistence else None}
    data, errors = {}, {}
    for k, p in paths.items():
        if k == "analysis":
            data[k] = read_json(p)
            if not isinstance(data[k], dict):
                raise ValueError(f"analysis JSON {p} is not a JSON object")
        else:
            data[k], errors[k] = _load(p)
    prov = {}
    for k, p in paths.items():
        exists = bool(p and p.exists())
        prov[k] = {"path": str(p) if p else None, "present": exists and data[k] is not None,
                   "exists": exists, "error": errors.get(k),
                   "sha256": sha256_file(p) if exists and p.is_file() else None}
    prov["configs_root"] = str(cr) if cr else None
    prov["results_root"] = str(rr) if rr else None
    prov["runs_dir_present"] = bool(rr and (rr / "runs").is_dir())
    return {**data, "paths": paths, "provenance": prov, "results_root": rr, "configs_root": cr}


# ----------------------------------------------------------------------------
# readings
# ----------------------------------------------------------------------------


def _margin_ratio(r: dict, name: str) -> str:
    """'2' in '+-2delta' from the margins the analysis used (large_margin / delta), never hard-coded."""
    m, d = num(r.get(f"{name}_margin")), num(r.get("delta"))
    if math.isfinite(m) and math.isfinite(d) and d > 0:
        return f"{m / d:g}"
    return "?"


def confirmatory_reading(r: dict, interaction: bool = False, delta: float | None = None) -> str:
    """Mechanical reading of one confirmatory test row (an analysis F1 / F2 / F3 `tests` entry)."""
    if not r or int(num(r.get("n", 0)) if finite(r.get("n", 0)) else 0) == 0:
        return "no complete pairs"
    tags = []
    if r.get("significant"):
        d = r.get("direction")
        if interaction:
            tags.append({"positive": "positive (d(a) > d(b))", "negative": "negative (d(a) < d(b))"}.get(d, f"significant ({d})"))
        else:
            tags.append({"positive": "benefit", "negative": "harm"}.get(d, f"significant ({d})"))
    if r.get("ci_inside_pm_equiv"):
        tags.append("equivalent (CI within ±δ)")
    elif r.get("ci_inside_pm_large"):
        rr = dict(r)
        if delta is not None and "delta" not in rr:
            rr["delta"] = delta
        tags.append(f"large effect excluded (CI within ±{_margin_ratio(rr, 'large')}δ)")
    return "; ".join(tags) if tags else "inconclusive"


def ci_flags(p: dict) -> str:
    """CI-only reading of an analysis `primary` / summary block (no test, so never benefit / harm)."""
    n = int(num(p.get("n", 0))) if p and finite(p.get("n", 0)) else 0
    if n == 0:
        return "no complete pairs"
    ci = _ci(p.get("t_ci"))
    if n < 2 or not ci or not all(math.isfinite(x) for x in ci):
        return "n < 2: no CI"
    tags = []
    if p.get("ci_excludes_zero"):
        tags.append("CI > 0" if ci[0] > 0 else "CI < 0")
    else:
        tags.append("CI includes 0")
    if p.get("ci_inside_pm_equiv"):
        tags.append("CI within ±δ")
    elif p.get("ci_inside_pm_large"):
        tags.append(f"CI within ±{_margin_ratio(p, 'large')}δ")
    return "; ".join(tags)


# ----------------------------------------------------------------------------
# tables (data)
# ----------------------------------------------------------------------------


def gates_tables(gates: dict | None, pre: dict | None) -> dict:
    """G1 / G2 / G3, W choice and cell labels.  gates.json is the source; the preregistration's frozen copy of the
    gate outcomes (no G1 rows) is the fallback, and the cell labels come from the preregistration (else none)."""
    out: dict = {"source": None, "G1_rows": [], "G1_tasks": [], "G1_thresholds": [], "G2_candidates": [],
                 "G2_S": [], "G3": [], "W": [], "labels": []}
    g = gates
    if g is None and pre is not None and isinstance(pre.get("gates"), dict) and pre["gates"]:
        pg = pre["gates"]
        g = {"G1": {"tasks": pg.get("G1_tasks", {})}, "G2": {"tasks": pg.get("G2", {})},
             "G3": {"rows": pg.get("G3", {})}, "resolved": pg.get("resolved", {})}
        out["source"] = "preregistration.json (gates; no G1 rows / S table)"
    elif g is not None:
        out["source"] = "gates.json"
    if g is not None:
        out["complete"] = g.get("complete")
        out["computed_utc"] = g.get("computed_utc")
        G1 = _d(g.get("G1"))
        for t, th in _d(G1.get("thresholds")).items():
            th = _d(th)
            out["G1_thresholds"].append({"task": t, **{k: th.get(k) for k in ("J_random", "A_ref", "normal", "weak")}})
        for key, r in _d(G1.get("rows")).items():
            r = _d(r)
            out["G1_rows"].append({"key": key, "task": r.get("task"), "gated": r.get("gated"), "rule": r.get("rule"),
                                   "threshold": r.get("threshold"), "median_auc": r.get("median_auc"),
                                   "auc_by_seed": {s: _d(v).get("auc") for s, v in _d(r.get("by_seed")).items()},
                                   "state": r.get("state"), "fallback": r.get("fallback")})
        for t, v in _d(G1.get("tasks")).items():
            v = _d(v)
            out["G1_tasks"].append({"task": t, **{k: v.get(k) for k in ("c1_status", "c1_cap", "fallback_required",
                                                                       "fallback_cap", "c1_exploratory")}})
        G2 = _d(g.get("G2"))
        for t, v in _d(G2.get("tasks")).items():
            v = _d(v)
            for lvl, c in _d(v.get("candidates")).items():
                c = _d(c)
                cond = _d(c.get("conditions"))
                out["G2_candidates"].append({"task": t, "level": lvl, "cap": v.get("cap"), "S_N": v.get("S_N"),
                                             "S": c.get("S"), "lower_bound": c.get("lower_bound"),
                                             "required_S": c.get("required_S"),
                                             "lower_bound_gt_0": cond.get("lower_bound_gt_0"),
                                             "S_ge_ratio_x_max_SN_0": cond.get("S_ge_ratio_x_max_SN_0"),
                                             "g1_pass": cond.get("g1_pass"), "pass": c.get("pass"),
                                             "why": c.get("why")})
        for key, s in _d(G2.get("S")).items():
            s = _d(s)
            out["G2_S"].append({"key": key, "S": s.get("S"), "lower_bound": _d(s.get("bootstrap")).get("lower_bound"),
                                "lower_q": _d(s.get("bootstrap")).get("lower_q"), "n_seeds": s.get("n_seeds"),
                                "n_checkpoints": s.get("n_checkpoints"), "x_signed_sqrt_S": s.get("x_signed_sqrt_S"),
                                "noise_var_ratio_sc_over_base": s.get("noise_var_ratio_sc_over_base"),
                                "state": s.get("state")})
        G3 = _d(g.get("G3"))
        for key, r in _d(G3.get("rows")).items():
            r = _d(r)
            out["G3"].append({"key": key, "K": r.get("K"), "flagged": r.get("flagged"), "status": r.get("status"),
                              "median_ratio_by_K": r.get("median_ratio_by_K"), "threshold": r.get("threshold"),
                              "n_checkpoints": r.get("n_checkpoints")})
        for t, v in _d(_d(g.get("resolved")).get("tasks")).items():
            v = _d(v)
            out["W"].append({"task": t, "W": v.get("W"), "W_passed": v.get("W_passed"), "W_status": v.get("W_status"),
                             "c1_cap": v.get("c1_cap"), "c1_exploratory": v.get("c1_exploratory")})
    if pre is not None:
        for c in pre.get("cells") or []:
            if not isinstance(c, dict) or "cell" not in c:
                continue
            out["labels"].append({"cell": c["cell"], "task": c.get("task"), "label": c.get("label"),
                                  "family": c.get("family"), "declared_family": c.get("declared_family"),
                                  "reasons": c.get("reasons") or [], "n_seeds": len(c.get("seeds") or []),
                                  "level": c.get("level"), "cap": c.get("cap"), "K": c.get("K"),
                                  "K_flagged": c.get("K_flagged")})
    return out


def _sign_flip(an: dict, fam: str, member: str) -> dict:
    src = an.get("interactions" if fam == "F2" else "simple_effects", {}).get(member, {})
    return (src.get("primary") or {}).get("sign_flip") or {}


def family_rows(an: dict, fam: str) -> dict:
    """One confirmatory family, every number copied from the analysis JSON (tests + the sign-flip block of the
    member's primary summary for the MC SE)."""
    F = an.get(fam) or {}
    rows = []
    for m in F.get("members", []):
        r = (F.get("tests") or {}).get(m, {})
        sf = _sign_flip(an, fam, m)
        src = an.get("interactions" if fam == "F2" else "simple_effects", {}).get(m, {})
        first = re.match(r"d\(([^)]*)\)", m) if fam == "F2" else None
        task = src.get("task") or task_of(first.group(1) if first else m, an)
        rows.append({"member": m, "task": task, "n": r.get("n"), "mean": r.get("mean"), "t_ci": r.get("t_ci"),
                     "bootstrap_ci": r.get("bootstrap_ci"), "y_mean_over_delta": r.get("y_mean_over_delta"),
                     "p": r.get("p"), "mc_se": sf.get("mc_se"), "flips": sf.get("flips"), "p_holm": r.get("p_holm"),
                     "significant": r.get("significant"), "direction": r.get("direction"),
                     "ci_inside_pm_equiv": r.get("ci_inside_pm_equiv"), "ci_inside_pm_large": r.get("ci_inside_pm_large"),
                     "equiv_margin": r.get("equiv_margin"), "large_margin": r.get("large_margin"),
                     "delta": (src.get("primary") or {}).get("delta"),
                     "reading": confirmatory_reading(r, interaction=fam == "F2",
                                             delta=(src.get("primary") or {}).get("delta"))})
    return {"family": fam, "holm_size": F.get("holm_size"), "members": F.get("members", []), "rows": rows}


def _ci_row(p: dict) -> dict:
    return {"n": p.get("n"), "mean": p.get("mean"), "t_ci": p.get("t_ci"), "bootstrap_ci": p.get("bootstrap_ci"),
            "y_mean_over_delta": p.get("y_mean_over_delta"), "delta": p.get("delta"),
            "ci_excludes_zero": p.get("ci_excludes_zero"), "ci_inside_pm_equiv": p.get("ci_inside_pm_equiv"),
            "ci_inside_pm_large": p.get("ci_inside_pm_large"), "ci_flags": ci_flags(p)}


def ci_only_rows(an: dict) -> dict:
    """Simple effects of the cells without a test (exploratory) and the excluded F2 interactions."""
    cells = []
    for cid, s in (an.get("simple_effects") or {}).items():
        if s.get("test"):
            continue
        cells.append({"cell": cid, "task": s.get("task"), "label": s.get("label"), "reasons": s.get("reasons", []),
                      **_ci_row(s.get("primary") or {})})
    inter = []
    for key, it in (an.get("interactions") or {}).items():
        if it.get("confirmatory"):
            continue
        inter.append({"contrast": key, "task": it.get("task"), "excluded_because": it.get("excluded_because"),
                      "n_shared_seeds": it.get("n_shared_seeds"), **_ci_row(it.get("primary") or {})})
    return {"cells": cells, "interactions": inter}


def practical_rows(an: dict) -> list[dict]:
    out = []
    for p in an.get("practical") or []:
        a, b = p.get("a") or {}, p.get("b") or {}
        out.append({"contrast": p.get("contrast"), "task": p.get("task"), "a_label": a.get("label"),
                    "b_label": b.get("label"), "n_missing_or_failed": len(p.get("missing_or_failed") or []),
                    **_ci_row(p.get("primary") or {})})
    return out


def secondary_rows(an: dict) -> dict:
    metrics, unstable = [], []
    for cid, s in (an.get("simple_effects") or {}).items():
        sec = s.get("secondary") or {}
        for k in SECONDARY:
            if k in sec:
                m = sec[k]
                metrics.append({"cell": cid, "label": s.get("label"), "metric": k, "n": m.get("n"), "mean": m.get("mean"),
                                "t_ci": m.get("t_ci"), "bootstrap_ci": m.get("bootstrap_ci"),
                                "ci_flags": ci_flags(m)})
        ur, ud = sec.get("unstable_rate") or {}, sec.get("unstable_paired_diff") or {}
        if ur or ud:
            unstable.append({"cell": cid, "label": s.get("label"),
                             "rate_off": (ur.get("off") or {}).get("rate"), "n_off": (ur.get("off") or {}).get("n"),
                             "rate_on": (ur.get("on") or {}).get("rate"), "n_on": (ur.get("on") or {}).get("n"),
                             "diff_n": ud.get("n"), "diff_mean": ud.get("mean"), "diff_t_ci": ud.get("t_ci"),
                             "diff_bootstrap_ci": ud.get("bootstrap_ci")})
    return {"metrics": metrics, "unstable": unstable}


def failure_rows(an: dict) -> dict:
    counts, sens = [], []
    for cid, s in (an.get("simple_effects") or {}).items():
        for arm in ARMS:
            c = (s.get("counts") or {}).get(arm) or {}
            counts.append({"cell": cid, "label": s.get("label"), "arm": arm,
                           **{k: c.get(k) for k in ("planned", "complete_valid", "failed", "unfinished", "audit_invalid")},
                           "pairs_missing_or_failed": len(s.get("pairs_missing_or_failed") or [])})
        w = s.get("sensitivity_worst_rank")
        if w:
            sf = w.get("sign_flip") or {}
            sens.append({"cell": cid, "n": w.get("n"), "mean_rank_diff": w.get("mean_rank_diff"),
                         "failed_on": w.get("failed_a"), "failed_off": w.get("failed_b"), "p": sf.get("p"),
                         "mc_se": sf.get("mc_se")})
    return {"counts": counts, "worst_rank": sens, "audit": an.get("audit"), "runs": an.get("runs")}


def dose_table(an: dict, drift: dict | None) -> dict:
    """The analysis' dose-response block as is.  If the analysis has none (status pending) but a drift file is
    given, x (drift) and y (analysis) are joined per cell for the scatter only; the Spearman correlations are not
    computed here (they are an analysis statistic) and are reported as absent."""
    d = an.get("dose_response") or {}
    out = {"status": d.get("status"), "source": "analysis", "spearman_x_y": d.get("spearman_x_y"),
           "spearman_x_abs_y": d.get("spearman_x_abs_y"), "drift_file": d.get("drift_file"),
           "drift_computed_utc": d.get("drift_computed_utc"), "cells": []}
    cells = d.get("cells") or {}
    if d.get("status") == "ok":
        for cid, v in cells.items():
            out["cells"].append({"cell": cid, "task": task_of(cid, an), "label": v.get("label"), "x": v.get("x"),
                                 "y": v.get("y"), "S_off": v.get("S_off"),
                                 "var_ratio_off": (v.get("noise_var_ratio_sc_over_base") or {}).get("off"),
                                 "var_ratio_on": (v.get("noise_var_ratio_sc_over_base") or {}).get("on"),
                                 "n_checkpoints_off": v.get("n_checkpoints_off")})
    elif drift is not None:
        out["source"] = "joined by the report: x from the drift file, y = analysis y_mean_over_delta (no Spearman)"
        for cid, s in (an.get("simple_effects") or {}).items():
            dc = (drift.get("cells") or {}).get(cid) or {}
            off, on = dc.get("off") or {}, dc.get("on") or {}
            out["cells"].append({"cell": cid, "task": s.get("task"), "label": s.get("label"),
                                 "x": off.get("x_signed_sqrt_S"),
                                 "y": (s.get("primary") or {}).get("y_mean_over_delta"), "S_off": off.get("S"),
                                 "var_ratio_off": off.get("noise_var_ratio_sc_over_base"),
                                 "var_ratio_on": on.get("noise_var_ratio_sc_over_base"),
                                 "n_checkpoints_off": off.get("n_checkpoints")})
    if drift is not None:
        same = (d.get("drift_computed_utc") == drift.get("computed_utc")) if d.get("status") == "ok" else None
        out["drift_input_matches_analysis"] = same
    return out


def drift_rows(drift: dict | None, pre: dict | None = None) -> dict:
    if drift is None:
        return {}
    rows = []
    for cid, v in (drift.get("cells") or {}).items():
        for arm in ARMS:
            a = v.get(arm)
            if not a:
                continue
            rows.append({"cell": cid, "label": v.get("label"), "arm": arm, "S": a.get("S"),
                         "x_signed_sqrt_S": a.get("x_signed_sqrt_S"),
                         "noise_var_ratio_sc_over_base": a.get("noise_var_ratio_sc_over_base"),
                         "sys_dot_over_base_raw_sq": a.get("sys_dot_over_base_raw_sq"),
                         "n_checkpoints": a.get("n_checkpoints"), "n_seeds": a.get("n_seeds"),
                         "episodes_median": a.get("episodes_median"), "skipped": a.get("skipped")})
    prov = {k: drift.get(k) for k in ("mode", "names", "seeds_per_cell", "computed_utc", "env_steps", "glob",
                                       "centre_k", "aux_seed")}
    if pre is not None:
        prov["analysis_code_equals_frozen"] = drift.get("analysis_code") == (pre.get("analysis_code") or {})
    return {"provenance": prov, "rows": rows}


# ----------------------------------------------------------------------------
# defensive per-cell scalars (direction / persistence summaries)
# ----------------------------------------------------------------------------

_PART = (("_se", "se"), ("_lo", "lo"), ("_hi", "hi"))
# keys naming the point value of one statistic's summary dict, in priority order (direction.summarize: "mean";
# persistence: "rho_pooled" / "af_pooled" / "pooled")
_VALUE_KEYS = ("value", "estimate", "est", "pooled", "rho_pooled", "af_pooled", "mean")
_LOHI = (("lo", "hi"), ("lower", "upper"), ("ci_lo", "ci_hi"))
_CI_KEY = re.compile(r"(^|_)ci(\d*)$")                     # ci, ci95, t_ci, bootstrap_ci, seed_boot_ci95
_N_KEYS = ("n", "n_items", "n_pairs", "n_checkpoints")
_DETAIL = re.compile(r"(^|_)(per_seed|by_seed|seed_means)$")   # per-seed detail: not a per-cell metric
_META = {"label", "task", "cell", "arm", "run_id", "path", "names", "seeds", "blocks", "status", "note", "notes",
         "definition", "method", "format"}
_DROP_SEGMENTS = {"stats"}


def _scalar(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str) and v.lower() in ("nan", "inf", "-inf", "+inf"):
        return float(v)
    return None


def _pair(v):
    if isinstance(v, (list, tuple)) and len(v) == 2 and all(_scalar(e) is not None for e in v):
        return _scalar(v[0]), _scalar(v[1])
    return None


def _stat_dict(v: dict) -> dict | None:
    """{"value", "se"?, "lo"?, "hi"?, "interval"?, "n"?} when `v` is one statistic's summary (it has a point-value
    key); the interval is taken from lo / hi-type keys, else the first 2-list under a *ci* key, else a nested
    "bootstrap" dict's q05 / q95 (persistence: a 90 % seed-bootstrap interval), else its "finite_only" q05 / q95
    (then "conditional": True and "n_nan": the NaN resamples); "interval" names the source."""
    key = next((k for k in _VALUE_KEYS if _scalar(v.get(k)) is not None), None)
    if key is None:
        # a summary whose point value is undefined (persistence: rho_pooled = null when a pooled denominator <= 0)
        key = next((k for k in _VALUE_KEYS if k in v and v[k] is None), None)
        if key is None:
            return None
    out = {"value": _scalar(v[key]) if v[key] is not None else float("nan")}
    if _scalar(v.get("se")) is not None:
        out["se"] = _scalar(v["se"])
    for a, b in _LOHI:
        if _scalar(v.get(a)) is not None and _scalar(v.get(b)) is not None:
            out.update(lo=_scalar(v[a]), hi=_scalar(v[b]), interval=f"{a}/{b}")
            break
    else:
        for k, x in v.items():
            if _CI_KEY.search(str(k)) and _pair(x):
                out["lo"], out["hi"] = _pair(x)
                out["interval"] = str(k)
                break
        else:
            b = v.get("bootstrap")
            fo = b.get("finite_only") if isinstance(b, dict) else None
            if isinstance(b, dict) and _scalar(b.get("q05")) is not None and _scalar(b.get("q95")) is not None:
                out.update(lo=_scalar(b["q05"]), hi=_scalar(b["q95"]), interval="bootstrap q05-q95")
            elif isinstance(fo, dict) and _scalar(fo.get("q05")) is not None and _scalar(fo.get("q95")) is not None:
                # persistence.seed_bootstrap: some resamples were NaN, so the quantiles are of the finite resamples
                # only; shown, but flagged as conditional (dashed in the figure), never as a plain interval
                k, nr = b.get("n_nan"), b.get("resamples")
                out.update(lo=_scalar(fo["q05"]), hi=_scalar(fo["q95"]), conditional=True,
                           interval=f"bootstrap q05-q95 of the finite resamples only (n_nan={k} of {nr}): conditional")
                if _scalar(k) is not None:
                    out["n_nan"] = _scalar(k)
    n = next((v[k] for k in _N_KEYS if _scalar(v.get(k)) is not None), None)
    if n is not None:
        out["n"] = _scalar(n)
    return out


def _flatten(d: dict, prefix: str = "", depth: int = 0) -> dict[str, dict]:
    """name -> {"value", "se", "lo", "hi", ...} from a nested per-cell dict: scalars (with _se / _lo / _hi /
    _ci siblings), statistic summary dicts (_stat_dict, not descended into), other dicts flattened with "/"
    (a "stats" level is dropped from the name; per-seed detail and metadata are skipped)."""
    out: dict[str, dict] = {}

    def put(name: str, part: str, x) -> None:
        out.setdefault(name, {})[part] = x

    for k, v in d.items():
        k = str(k)
        if k in _META or k.startswith("_") or _DETAIL.search(k):
            continue
        name = f"{prefix}{k}"
        x = _scalar(v)
        if x is not None:
            base, part = name, "value"
            for suf, p in _PART:
                if name.endswith(suf) and len(name) > len(suf):
                    base, part = name[: -len(suf)], p
                    break
            put(base, part, x)
        elif _pair(v) and (_CI_KEY.search(k) or k == "interval"):
            m = _CI_KEY.search(name)
            base = name[: m.start()] if m and m.start() > len(prefix) else (prefix.rstrip("/") or name)
            put(base, "lo", _pair(v)[0])
            put(base, "hi", _pair(v)[1])
            put(base, "interval", k)
        elif isinstance(v, dict) and depth < 6:
            sd = _stat_dict(v)
            if sd is not None:
                for part, xx in sd.items():
                    put(name, part, xx)
            else:
                sub = prefix if k in _DROP_SEGMENTS else name + "/"
                for kk, vv in _flatten(v, sub, depth + 1).items():
                    for part, xx in vv.items():
                        put(kk, part, xx)
    return out


def cell_metrics(obj) -> dict[str, dict[str, dict]]:
    """{cell: {metric: {"value", "se", "lo", "hi", "interval", "n"}}} from a direction / persistence summary of
    unknown exact layout: the per-cell dict is obj["cells"] (or "per_cell" / "by_cell"), else every top-level
    dict-valued key that looks like a cell id (contains a dot).  A cell key may carry an arm ("<cell>|off")."""
    if not isinstance(obj, dict):
        return {}
    cells = None
    for k in ("cells", "per_cell", "by_cell"):
        if isinstance(obj.get(k), dict):
            cells = obj[k]
            break
    if cells is None:
        cells = {k: v for k, v in obj.items() if isinstance(v, dict) and "." in str(k) and not str(k).startswith("_")}
    out = {}
    for cid, v in cells.items():
        if isinstance(v, dict):
            m = {n: x for n, x in _flatten(v).items() if "value" in x or "lo" in x}
            if m:
                out[str(cid)] = m
    return out


def _metric_order(cm: dict, prefer: tuple[str, ...]) -> list[str]:
    """Metric names in first-appearance order, those matching the `prefer` regexes first (in pattern order)."""
    names = []
    for v in cm.values():
        for k in v:
            if k not in names:
                names.append(k)
    pri = [n for p in prefer for n in names if re.search(p, n, flags=re.IGNORECASE)]
    seen, ordered = set(), []
    for n in pri + names:
        if n not in seen:
            seen.add(n)
            ordered.append(n)
    return ordered


def _is_count(name: str) -> bool:
    return bool(re.search(r"(^|/)(n|n_[a-z_]+|count|episodes[a-z_]*)$", name))


# ----------------------------------------------------------------------------
# resources and run states
# ----------------------------------------------------------------------------


def _float0(v) -> float:
    x = num(v)
    return x if math.isfinite(x) else 0.0


def _int0(v) -> int:
    return int(_float0(v))


def _block_of(run_id: str) -> str:
    p = run_id.split(".")
    return p[1] if len(p) > 2 and p[0] == "fu" else "other"


def resources_table(results_root: Path | None, manifest: dict | None) -> dict:
    """Sums over every run directory's resources/session_*.json via sc_rl.harness.run_resource_totals (train / eval
    transitions, CPU and wall seconds; sessions are flushed every update, so a running run counts up to its last one)
    per block, run states per block, the frozen Stage 1 runs by cell and state (manifest rows without a run
    directory count as not_started), and the offline sessions of <results>/resources/extra_sessions.jsonl."""
    out: dict = {"by_block": {}, "stage1_by_cell": {}, "offline": [], "stage1_states": {}}
    if results_root is None:
        return out
    rd = Path(results_root) / "runs"
    state_of: dict[str, str] = {}
    if rd.is_dir():
        for d in sorted(rd.iterdir()):
            if not d.is_dir() or not d.name.startswith("fu."):
                continue
            st = d / "status.json"
            try:
                state = read_json(st)["state"] if st.exists() else "no_status"
            except Exception:  # noqa: BLE001 - a status file being rewritten by a live run
                state = "unreadable_status"
            state_of[d.name] = state
            b = out["by_block"].setdefault(_block_of(d.name), {"runs": 0, "states": Counter(), "sessions": 0,
                                                               "train_transitions": 0, "eval_transitions": 0,
                                                               "cpu_seconds": 0.0, "wall_seconds": 0.0})
            b["runs"] += 1
            b["states"][state] += 1
            try:
                tot = run_resource_totals(d)
            except Exception:  # noqa: BLE001 - a session file being replaced right now: counted next time
                tot = {}
            b["sessions"] += _int0(tot.get("sessions"))
            for f in ("train_transitions", "eval_transitions"):
                b[f] += _int0(tot.get(f))
            for f in ("cpu_seconds", "wall_seconds"):
                b[f] += _float0(tot.get(f))
    for b in out["by_block"].values():
        b["states"] = dict(b["states"])
        b["cpu_hours"] = b["cpu_seconds"] / 3600.0
        b["wall_hours"] = b["wall_seconds"] / 3600.0
    if manifest is not None:
        tot = Counter()
        for r in manifest.get("runs", []):
            st = state_of.get(r["run_id"], "not_started")
            out["stage1_by_cell"].setdefault(r["np"]["cell"], Counter())[st] += 1
            tot[st] += 1
        out["stage1_by_cell"] = {k: dict(v) for k, v in out["stage1_by_cell"].items()}
        out["stage1_states"] = dict(tot)
    ex = Path(results_root) / "resources" / "extra_sessions.jsonl"
    if ex.exists():
        agg: dict = {}
        for e in read_jsonl(ex):
            k = (e.get("phase"), e.get("kind"))
            a = agg.setdefault(k, {"phase": k[0], "kind": k[1], "sessions": 0, "cpu_seconds": 0.0, "wall_seconds": 0.0,
                                   "train_transitions": 0, "eval_transitions": 0})
            a["sessions"] += 1
            for f in ("cpu_seconds", "wall_seconds"):
                a[f] += _float0(e.get(f))
            for f in ("train_transitions", "eval_transitions"):
                a[f] += _int0(e.get(f))
        for a in agg.values():
            a["cpu_hours"] = a["cpu_seconds"] / 3600.0
        out["offline"] = list(agg.values())
    return out


# ----------------------------------------------------------------------------
# learning curves
# ----------------------------------------------------------------------------


def run_curve(run_dir: Path, key: str = "undisc_return") -> dict | None:
    """One run's evaluation curve as in sc_rl.followup.analysis.curve (learner, actual env steps, file order),
    with the eval tags (step0, calibration_end, interval..., final)."""
    p = Path(run_dir) / "eval.jsonl"
    if not p.exists():
        return None
    ev = read_jsonl(p)
    x, y = fu_curve(ev, key)
    tags = [e.get("tag") for e in ev if "learner" in e and key in e["learner"]]
    if len(x) == 0:
        return None
    return {"x": x, "y": y, "tags": tags}


def _aggregate(use: dict[str, dict], modal: tuple) -> dict:
    """Mean / SE (ddof 1) per schedule position over curves that all follow the tag sequence `modal`."""
    if not use:
        return {"n": 0, "runs": [], "tags": list(modal), "n_points": len(modal)}
    X = np.array([c["x"] for c in use.values()], dtype=float)
    Y = np.array([c["y"] for c in use.values()], dtype=float)
    n = len(use)
    se = Y.std(0, ddof=1) / math.sqrt(n) if n > 1 else np.full(Y.shape[1], np.nan)
    return {"n": n, "runs": sorted(use), "tags": list(modal), "n_points": len(modal), "x_mean": X.mean(0).tolist(),
            "x_min": X.min(0).tolist(), "x_max": X.max(0).tolist(), "mean": Y.mean(0).tolist(), "se": se.tolist()}


def mean_se_curve(run_dirs: list[Path], key: str = "undisc_return") -> dict:
    """Mean and SE (sd / sqrt n, ddof 1) across (unpaired) runs at each point of the common eval schedule: runs are
    aligned by position in their tag sequence, and only runs whose tag sequence equals the most common one are used
    (x = mean env steps at that position).  Used for the SC-off pilots; Stage 1 uses paired_mean_se_curves."""
    curves = {}
    for d in run_dirs:
        c = run_curve(d, key)
        if c is not None:
            curves[Path(d).name] = c
    if not curves:
        return {"n": 0, "runs": [], "excluded_schedule": []}
    modal = Counter(tuple(c["tags"]) for c in curves.values()).most_common(1)[0][0]
    use = {k: c for k, c in curves.items() if tuple(c["tags"]) == modal}
    return {**_aggregate(use, modal), "excluded_schedule": sorted(set(curves) - set(use))}


def paired_mean_se_curves(pairs: dict, key: str = "undisc_return") -> tuple[dict, list[dict]]:
    """({"off": curve, "on": curve}, excluded) over seed pairs {seed: {"off": run dir, "on": run dir}}: the modal
    tag sequence is taken over both arms, and a seed is dropped from BOTH arms when either arm has no eval curve
    or a different schedule (so both arms always plot the same seeds); excluded = [{"seed", "arms", "reason"}]."""
    cur = {s: {arm: run_curve(a[arm], key) for arm in ARMS} for s, a in pairs.items()}
    tags = [tuple(c["tags"]) for a in cur.values() for c in a.values() if c is not None]
    modal = Counter(tags).most_common(1)[0][0] if tags else ()
    keep, excl = [], []
    for s in sorted(cur):
        none = [arm for arm in ARMS if cur[s][arm] is None]
        other = [arm for arm in ARMS if cur[s][arm] is not None and tuple(cur[s][arm]["tags"]) != modal]
        if none or other:
            excl.append({"seed": s, "arms": none + other,
                         "reason": "; ".join(([f"no eval curve ({', '.join(none)})"] if none else [])
                                             + ([f"eval schedule differs from the modal one ({', '.join(other)})"]
                                                if other else []))})
        else:
            keep.append(s)
    out = {}
    for arm in ARMS:
        out[arm] = {**_aggregate({Path(pairs[s][arm]).name: cur[s][arm] for s in keep}, modal), "seeds": keep,
                    "excluded_schedule": sorted(Path(pairs[e["seed"]][arm]).name for e in excl if arm in e["arms"])}
    return out, excl


def _seed_key(s) -> str:
    """Seed ids as the analysis' d_by_seed keys ("300"; a JSON "300.0" or 300 maps to the same key)."""
    x = num(s)
    return str(int(x)) if math.isfinite(x) and x == int(x) else str(s)


def stage1_curve_groups(results_root: Path, manifest: dict, pre: dict | None = None,
                        analysis: dict | None = None) -> dict:
    """{cell: {"pairs": {seed: {"off": dir, "on": dir}}, "source": str, "n_analysis": int | None, "dropped": [...]}}.

    With the analysis JSON (the normal case) a cell's pairs are exactly the seeds of its simple effect
    (simple_effects[cell].d_by_seed with a finite d: both arms complete, audit-valid and with a finite AUC when the
    analysis ran), so the curve n equals the F-table n; a listed seed whose run is no longer complete or has no run
    directory is dropped and listed.  A cell the analysis does not cover falls back to the live rule (both arms
    complete now and, with a preregistration, passing the run audit; without one the audit is skipped:
    source says so)."""
    from ..analyze import run_audit

    rows = manifest.get("runs", [])
    rid: dict = {}
    for r in rows:
        rid.setdefault(r["np"]["cell"], {}).setdefault(_seed_key(r["spec"]["seed"]), {})[r["np"]["arm"]] = r["run_id"]
    rd = Path(results_root) / "runs"

    def state(run_id: str) -> str:
        st = rd / run_id / "status.json"
        try:
            return read_json(st).get("state", "no_state") if st.exists() else "no_status"
        except Exception:  # noqa: BLE001 - a status file being rewritten by a live run
            return "unreadable_status"

    se = (analysis or {}).get("simple_effects") or {}
    invalid, audited = None, False
    out = {}
    for cell, seeds in rid.items():
        dbs = (se.get(cell) or {}).get("d_by_seed")
        if isinstance(dbs, dict):
            want = [s for s, v in dbs.items() if finite(v)]
            pairs, dropped = {}, []
            for s in sorted(want, key=lambda k: num(k) if finite(k) else math.inf):
                a = seeds.get(_seed_key(s), {})
                bad = {arm: ("not in the manifest" if arm not in a else state(a[arm])) for arm in ARMS}
                bad = {arm: v for arm, v in bad.items() if v != "complete"}
                if bad:
                    dropped.append({"seed": _seed_key(s), "why": ", ".join(f"{arm}: {v}" for arm, v in bad.items())})
                else:
                    pairs[_seed_key(s)] = {arm: rd / a[arm] for arm in ARMS}
            out[cell] = {"pairs": pairs, "source": "analysis d_by_seed (the simple effect's complete pairs)",
                         "n_analysis": len(want), "dropped": dropped}
            continue
        if invalid is None:
            invalid = set()
            if pre is not None:
                au = run_audit(results_root, pre, rows)
                invalid = {x["run_id"] for x in au["code_hash_mismatch"] + au["config_hash_mismatch"]}
                audited = True
        pairs = {s: {arm: rd / a[arm] for arm in ARMS} for s, a in sorted(seeds.items())
                 if all(arm in a and state(a[arm]) == "complete" and a[arm] not in invalid for arm in ARMS)}
        out[cell] = {"pairs": pairs, "n_analysis": None, "dropped": [],
                     "source": "live run states (cell not in the analysis JSON): both arms complete now"
                               + (", run audit passed" if audited else "; run audit SKIPPED (no preregistration)")}
    return out


def pilot_curve_groups(results_root: Path, block: str = "pilot_stress") -> dict:
    """{pilot config: {"off": [complete run dirs]}} for the Stage 0 pilots (SC-off only; grouped by run id without
    the seed)."""
    out: dict = {}
    for d in sorted((Path(results_root) / "runs").glob(f"fu.{block}.*")):
        st = d / "status.json"
        if not (st.exists() and read_json(st).get("state") == "complete"):
            continue
        man = d / "manifest.json"
        sc = bool(read_json(man).get("config", {}).get("sc")) if man.exists() else False
        key = re.sub(r"\.s\d+$", "", d.name[len(f"fu.{block}."):])
        out.setdefault(key, {}).setdefault("on" if sc else "off", []).append(d)
    return out


def curves_data(groups: dict) -> dict:
    """Unpaired groups {group: {arm: [run dirs]}} -> {group: {arm: mean_se_curve}} (pilots)."""
    return {g: {arm: mean_se_curve(dirs) for arm, dirs in arms.items()} for g, arms in groups.items()}


def stage1_curves_data(groups: dict) -> tuple[dict, dict]:
    """stage1_curve_groups output -> ({cell: {"off": curve, "on": curve}}, {cell: pairing record}); the pairing
    record: source, n pairs in the analysis, n plotted (both arms), seeds dropped (run state) or excluded (no
    eval curve / other schedule)."""
    cd, pairing = {}, {}
    for cell, g in groups.items():
        c, excl = paired_mean_se_curves(g["pairs"])
        cd[cell] = c
        pairing[cell] = {"source": g["source"], "n_analysis": g["n_analysis"], "n_plotted": c["off"]["n"],
                         "dropped": g["dropped"], "excluded": excl}
    return cd, pairing


# ----------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                         "grid.linestyle": "-", "axes.axisbelow": True, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 8, "axes.titlesize": 9, "legend.fontsize": 7,
                         "legend.frameon": False})
    return plt


def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return str(path)


def interim_text(an: dict | None) -> str | None:
    """The banner of every figure drawn from an interim analysis (or from Stage 1 runs read for one), else None."""
    if not an or not an.get("interim"):
        return None
    r = an.get("runs") or {}
    return (f"INTERIM analysis ({an.get('computed_utc')}): {r.get('terminal')}/{r.get('frozen')} frozen runs terminal; "
            "not the confirmatory reading")


def _banner(fig, text: str | None, title: str | None = None) -> None:
    """Figure title line(s): an optional INTERIM banner above an optional title, then the layout."""
    lines = [t for t in (text, title) if t]
    if not lines:
        fig.tight_layout()
        return
    fig.suptitle("\n".join(lines), fontsize=8 if title is None else 9, color=INK if title else INK2, x=0.01, ha="left")
    reserve = 0.08 + 0.16 * len(lines)                  # inches for the suptitle, added on top of the panels
    fig.set_figheight(fig.get_figheight() + reserve)
    fig.tight_layout(rect=(0, 0, 1, 1 - reserve / fig.get_figheight()))


def _bands(ax, equiv: float | None, large: float | None, vertical: bool = True) -> None:
    span = ax.axvspan if vertical else ax.axhspan
    line = ax.axvline if vertical else ax.axhline
    if large is not None and math.isfinite(large):
        span(-large, large, color=BAND_LARGE, zorder=0, lw=0)
    if equiv is not None and math.isfinite(equiv):
        span(-equiv, equiv, color=BAND_EQ, zorder=0.5, lw=0)
    line(0, color=AXIS, lw=0.8, zorder=1)


def _task_delta(an: dict, pre: dict | None, task: str) -> tuple[float, float | None, float | None, str]:
    """(delta, equivalence margin, large margin) of a task: delta as the analysis used it (a primary block with a
    delta), else the preregistration's reference, else the equivalence margin."""
    delta, src = float("nan"), None
    for s in (an.get("simple_effects") or {}).values():
        if s.get("task") == task and finite((s.get("primary") or {}).get("delta")):
            delta, src = num(s["primary"]["delta"]), "analysis"
            break
    if not math.isfinite(delta) and pre is not None and task in (pre.get("reference") or {}):
        delta, src = num(pre["reference"][task].get("delta")), "preregistration"
    eq = ((an.get("rules") or {}).get("endpoints") or {}).get("equivalence", {}).get(task, {})
    if not math.isfinite(delta) and finite(eq.get("equiv")):
        delta, src = num(eq["equiv"]), "equivalence margin"
    e = num(eq.get("equiv")) if finite(eq.get("equiv")) else None
    lg = num(eq.get("large")) if finite(eq.get("large")) else None
    return delta, e, lg, src or "none"


def _tasks(an: dict) -> list[str]:
    ts = {s.get("task") for s in (an.get("simple_effects") or {}).values() if s.get("task")}
    return [t for t in TASK_ORDER if t in ts] + sorted(ts - set(TASK_ORDER))


def _forest_panel(ax, rows: list[dict], delta: float, equiv, large, title: str) -> None:
    """rows: {"label", "mean", "t_ci", "style": (marker, filled)}; plotted in delta units."""
    _bands(ax, equiv / delta if equiv and math.isfinite(delta) else None,
           large / delta if large and math.isfinite(delta) else None)
    for i, r in enumerate(rows):
        yy = len(rows) - 1 - i
        m, ci = num(r.get("mean")), _ci(r.get("t_ci"))
        marker, filled, color = r["style"]
        if math.isfinite(m) and math.isfinite(delta):
            if ci and all(math.isfinite(c) for c in ci):
                ax.plot([ci[0] / delta, ci[1] / delta], [yy, yy], color=color, lw=1.2, solid_capstyle="round",
                        zorder=3)
            ax.plot([m / delta], [yy], marker=marker, ms=5.5, color=color, mfc=color if filled else SURFACE,
                    mew=1.2, zorder=4, ls="none")
        else:
            ax.text(0, yy, "no complete pairs", ha="center", va="center", fontsize=7, color=MUTED, zorder=4)
    ext = [abs(v) for v in (equiv / delta if equiv and math.isfinite(delta) else None,
                            large / delta if large and math.isfinite(delta) else None) if v is not None]
    for r in rows:
        if math.isfinite(delta):
            ext += [abs(num(r.get("mean"))) / delta] + [abs(c) / delta for c in (_ci(r.get("t_ci")) or [])]
    ext = [e for e in ext if math.isfinite(e)]
    lim = 1.12 * max(ext) if ext and max(ext) > 0 else 1.0
    ax.set_xlim(-lim, lim)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["label"] for r in reversed(rows)], fontsize=7)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("effect / δ  (dark band ±equivalence margin, light band ±large-effect margin)")
    ax.set_title(title, loc="left")
    ax.grid(axis="y", visible=False)


def _legend_markers(fig, items):
    """Figure-level legend below the panels (never on top of the data)."""
    from matplotlib.lines import Line2D

    h = [Line2D([], [], marker=m, ls="none", color=c, mfc=c if f else SURFACE, mew=1.2, ms=5.5, label=l)
         for l, (m, f, c) in items]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(h), fontsize=7)


def fig_forest(an: dict, pre: dict | None, out: Path) -> str | None:
    """Per task: every cell's mean d / delta with the 95 % paired-t CI / delta; F1 diamond, F3 circle (filled),
    exploratory hollow circle; family in the tick label."""
    tasks = _tasks(an)
    if not tasks:
        return None
    plt = _plt()
    order = [c["cell"] for c in (pre or {}).get("cells", [])] or list(an.get("simple_effects", {}))
    order += [c for c in an.get("simple_effects", {}) if c not in order]
    fam_rank = {"F1": 0, "F3": 1}
    per = []
    for t in tasks:
        rows = []
        for cid in order:
            s = (an.get("simple_effects") or {}).get(cid)
            if not s or s.get("task") != t:
                continue
            p = s.get("primary") or {}
            fam = s.get("family") if s.get("test") else None
            style = ("D", True, C_BLUE) if fam == "F1" else ("o", True, C_BLUE) if fam else ("o", False, MUTED)
            tag = fam or "exploratory"
            rows.append({"label": f"{short_cell(cid)}  [{tag}] n={p.get('n', 0)}", "mean": p.get("mean"),
                         "t_ci": p.get("t_ci"), "style": style, "_rank": fam_rank.get(fam, 2)})
        rows.sort(key=lambda r: r["_rank"])
        per.append((t, rows))
    fig, axes = plt.subplots(len(per), 1, figsize=(7.2, sum(0.9 + 0.32 * len(r) for _, r in per)),
                             squeeze=False, gridspec_kw={"height_ratios": [max(1, len(r)) for _, r in per]})
    for ax, (t, rows) in zip(axes[:, 0], per):
        delta, eq, lg, _ = _task_delta(an, pre, t)
        _forest_panel(ax, rows, delta, eq, lg, f"{t}: SC-on − SC-off, mean d / δ (δ = {fmt(delta)}), 95 % paired-t CI")
    _legend_markers(fig, [("F1 (confirmatory)", ("D", True, C_BLUE)), ("F3 (confirmatory)", ("o", True, C_BLUE)),
                          ("exploratory (CI only)", ("o", False, MUTED))])
    _banner(fig, interim_text(an))
    return _save(fig, out)


def fig_contrasts(an: dict, pre: dict | None, out: Path, kind: str = "interactions") -> str | None:
    """kind "interactions": F2 contrasts (confirmatory filled, excluded hollow); kind "practical": the practical
    contrasts (CI only).  Mean / delta with the 95 % paired-t CI / delta, per task."""
    items = []
    if kind == "interactions":
        conf = set((an.get("F2") or {}).get("members", []))
        for key, it in (an.get("interactions") or {}).items():
            c = it.get("confirmatory", key in conf)
            p = it.get("primary") or {}
            items.append((it.get("task") or task_of(it.get("a", key), an),
                          {"label": f"d({short_cell(it.get('a', '?'))}) − d({short_cell(it.get('b', '?'))})"
                                    f"  [{'F2' if c else 'excluded'}] n={p.get('n', 0)}",
                           "mean": p.get("mean"), "t_ci": p.get("t_ci"),
                           "style": ("s", True, C_AQUA) if c else ("s", False, MUTED), "_rank": 0 if c else 1}))
        title = "interaction d(a) − d(b) / δ, 95 % paired-t CI"
        legend = [("F2 (confirmatory)", ("s", True, C_AQUA)), ("excluded (exploratory member, CI only)", ("s", False, MUTED))]
    else:
        for p in an.get("practical") or []:
            pr, a, b = p.get("primary") or {}, p.get("a") or {}, p.get("b") or {}
            expl = "exploratory" in (a.get("label"), b.get("label"))
            items.append((p.get("task"), {"label": f"{short_cell(a.get('cell', '?'))}[{a.get('arm')}] − "
                                                   f"{short_cell(b.get('cell', '?'))}[{b.get('arm')}] n={pr.get('n', 0)}",
                                          "mean": pr.get("mean"), "t_ci": pr.get("t_ci"),
                                          "style": ("o", not expl, C_AQUA if not expl else MUTED), "_rank": 0}))
        title = "practical contrast arm a − arm b / δ, 95 % paired-t CI (CI only, no test)"
        legend = [("both cells confirmatory", ("o", True, C_AQUA)), ("involves an exploratory cell", ("o", False, MUTED))]
    if not items:
        return None
    plt = _plt()
    tasks = [t for t in TASK_ORDER if any(i[0] == t for i in items)] + sorted({i[0] for i in items} - set(TASK_ORDER))
    per = [(t, sorted([r for tt, r in items if tt == t], key=lambda r: r["_rank"])) for t in tasks]
    fig, axes = plt.subplots(len(per), 1, figsize=(7.2, sum(0.9 + 0.34 * len(r) for _, r in per)), squeeze=False,
                             gridspec_kw={"height_ratios": [max(1, len(r)) for _, r in per]})
    for ax, (t, rows) in zip(axes[:, 0], per):
        delta, eq, lg, _ = _task_delta(an, pre, t)
        _forest_panel(ax, rows, delta, eq, lg, f"{t}: {title} (δ = {fmt(delta)})")
    _legend_markers(fig, legend)
    _banner(fig, interim_text(an))
    return _save(fig, out)


def fig_curves(cd: dict, out: Path, title: str, ncols: int = 4, panel_tags: dict | None = None,
               interim: str | None = None) -> str | None:
    """Small multiples: one panel per group (cell), mean +-1 SE of the eval undiscounted return vs env steps, one
    line per arm present.  panel_tags {group: "F1" | "F3" | "exploratory" | ...} is appended to the panel title
    (an exploratory panel's title is greyed); interim is the INTERIM banner (interim_text)."""
    groups = list(cd)
    if not any(isinstance(v, dict) and v.get("n", 0) for g in groups for v in cd[g].values()):
        return None
    panel_tags = panel_tags or {}
    plt = _plt()
    ncols = min(ncols, len(groups))
    nrows = math.ceil(len(groups) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.1 * nrows + 0.5), squeeze=False)
    for i, g in enumerate(groups):
        ax = axes[i // ncols, i % ncols]
        any_line = False
        for arm in ARMS:
            c = cd[g].get(arm)
            if not c or not c.get("n"):
                continue
            x, m, se = (np.asarray(c[k], dtype=float) for k in ("x_mean", "mean", "se"))
            ax.plot(x / 1e6, m, color=ARM_COLOR[arm], lw=1.0, label=f"{ARM_NAME[arm]} (n={c['n']})")
            if np.isfinite(se).any():
                ax.fill_between(x / 1e6, m - se, m + se, color=ARM_COLOR[arm], alpha=0.18, lw=0)
            any_line = True
        if not any_line:
            ax.text(0.5, 0.5, "no complete runs", transform=ax.transAxes, ha="center", va="center", color=MUTED)
        tag = panel_tags.get(g)
        ax.set_title((short_cell(g) if g.split(".")[0] in TASK_ORDER else g) + (f"  [{tag}]" if tag else ""),
                     fontsize=8, loc="left", color=MUTED if tag == "exploratory" else INK)
        if any_line:
            ax.legend(loc="best", fontsize=6)
        if i % ncols == 0:
            ax.set_ylabel("eval undiscounted return")
        if i + ncols >= len(groups):
            ax.set_xlabel("env steps (M)")
    for j in range(len(groups), nrows * ncols):
        axes[j // ncols, j % ncols].set_visible(False)
    _banner(fig, interim, title + "  (mean ± 1 SE over seeds, 12-point eval schedule)")
    return _save(fig, out)


def fig_dose(dose: dict, out: Path, interim: str | None = None) -> str | None:
    pts = [c for c in dose.get("cells", []) if finite(c.get("x")) and finite(c.get("y"))]
    if not pts:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.margins(x=0.08, y=0.14)          # room for the point labels below the title
    for c in pts:
        col = TASK_COLOR.get(c.get("task"), C_AQUA)
        filled = c.get("label") == "confirmatory"
        ax.plot([num(c["x"])], [num(c["y"])], "o", ms=6, color=col, mfc=col if filled else SURFACE, mew=1.2, ls="none")
        ax.annotate(f"{' '.join(split_id(c['cell']))}\nvr {fmt(c.get('var_ratio_off'), 3)} | {fmt(c.get('var_ratio_on'), 3)}",
                    (num(c["x"]), num(c["y"])), textcoords="offset points", xytext=(5, 4), fontsize=6, color=INK2)
    from matplotlib.lines import Line2D

    tasks = sorted({c.get("task") for c in pts}, key=lambda t: TASK_ORDER.index(t) if t in TASK_ORDER else 9)
    h = [Line2D([], [], marker="o", ls="none", color=TASK_COLOR.get(t, C_AQUA), ms=6, label=t) for t in tasks]
    h += [Line2D([], [], marker="o", ls="none", color=MUTED, mfc=SURFACE, ms=6, label="exploratory (hollow)")]
    ax.legend(handles=h, loc="best")
    sx, sa = dose.get("spearman_x_y") or {}, dose.get("spearman_x_abs_y") or {}
    if sx:
        sub = (f"Spearman (x, y) rho = {fmt(sx.get('rho'), 3)} (p = {fmt(sx.get('p'), 3)}, n = {sx.get('n')}); "
               f"(x, |y|) rho = {fmt(sa.get('rho'), 3)} (p = {fmt(sa.get('p'), 3)})")
    else:
        sub = "Spearman not in the analysis JSON (points joined by the report from the drift file)"
    ax.set_title("dose-response: x = signed sqrt S (SC-off arm), y = mean d / δ\n" + sub, loc="left", fontsize=8)
    ax.set_xlabel("x = signed sqrt of pooled S (SC-off, diag_050 + diag_090)")
    ax.set_ylabel("y = mean d / δ")
    ax.text(0.99, 0.01, "vr = Σ noise_var(SC) / Σ noise_var(off), measured on the SC-off | SC-on arm",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=MUTED)
    _banner(fig, interim)
    return _save(fig, out)


def fig_metric_bars(cm: dict, out: Path, title: str, prefer: tuple[str, ...] = (), max_panels: int = 6) -> tuple[str | None, list[str]]:
    """One panel per metric, one bar per cell; error bars from _lo / _hi when present (CI), else +-1 SE."""
    names = [n for n in _metric_order(cm, prefer) if not _is_count(n)]
    names = [n for n in names if any(finite(cm[c].get(n, {}).get("value")) for c in cm)]
    shown = names[:max_panels]
    if not shown:
        return None, []
    plt = _plt()
    cells = list(cm)
    ncols = min(2, len(shown))
    nrows = math.ceil(len(shown) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 0.9 + 0.28 * len(cells) * nrows + 0.6 * nrows),
                             squeeze=False)
    for i, name in enumerate(shown):
        ax = axes[i // ncols, i % ncols]
        kinds = set()
        for j, c in enumerate(cells):
            v = cm[c].get(name, {})
            x = num(v.get("value"))
            yy = len(cells) - 1 - j
            if not math.isfinite(x):
                ax.text(0, yy, " n/a" if v else " —", va="center", ha="left", fontsize=6, color=MUTED)
                continue
            ax.barh(yy, x, height=0.6, color=C_BLUE, lw=0)
            lo, hi, se = num(v.get("lo")), num(v.get("hi")), num(v.get("se"))
            if math.isfinite(lo) and math.isfinite(hi) and v.get("conditional"):
                ax.plot([lo, hi], [yy, yy], color=INK, lw=0.9, ls=(0, (2, 1.5)))
                kinds.add("dashed = finite-only q05-q95")
            elif math.isfinite(lo) and math.isfinite(hi):
                ax.plot([lo, hi], [yy, yy], color=INK, lw=0.9)
                kinds.add(str(v.get("interval", "lo/hi")))
            elif math.isfinite(se):
                ax.plot([x - se, x + se], [yy, yy], color=INK, lw=0.9)
                kinds.add("±1 SE")
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.set_yticks(range(len(cells)))
        ax.set_yticklabels(list(reversed(cells)) if i % ncols == 0 else [], fontsize=6)
        ax.set_title(name + (f"\n(bars: {', '.join(sorted(kinds))})" if kinds else ""), fontsize=7, loc="left")
        ax.set_ylim(-0.7, len(cells) - 0.3)
        ax.grid(axis="y", visible=False)
    for j in range(len(shown), nrows * ncols):
        axes[j // ncols, j % ncols].set_visible(False)
    _banner(fig, None, title)
    return _save(fig, out), shown


# ----------------------------------------------------------------------------
# markdown
# ----------------------------------------------------------------------------


def margins(an: dict, pre: dict | None = None) -> dict:
    """{task: {"delta", "delta_source", "equiv", "large"}}: delta as the analysis used it (else the preregistration's
    reference, else the equivalence margin) and the margins of the analysis rules.endpoints.equivalence (copied)."""
    eq = ((an.get("rules") or {}).get("endpoints") or {}).get("equivalence") or {}
    tasks = _tasks(an) + [t for t in eq if t not in _tasks(an)]
    out = {}
    for t in tasks:
        d, e, lg, src = _task_delta(an, pre, t)
        out[t] = {"delta": d, "delta_source": src, "equiv": e, "large": lg}
    return out


def margins_md(M: dict) -> list[str]:
    """One line per task with delta and the +- margins the readings use (F_DIGITS significant digits)."""
    out = []
    for t, m in M.items():
        out.append(f"- {t}: δ = {fmt(m['delta'], F_DIGITS)} ({m['delta_source']}); equivalence margin ±"
                   f"{fmt(m['equiv'], F_DIGITS)}; large-effect margin "
                   + (f"±{fmt(m['large'], F_DIGITS)}" if m["large"] is not None else "none (not preregistered)"))
    return out


def _family_md(F: dict, interaction: bool, M: dict | None = None) -> list[str]:
    head = ["contrast" if interaction else "cell", "n pairs", "mean d", "95% t-CI", "bootstrap CI", "d/δ",
            "p (MC sign-flip)", "MC SE", "Holm p", "Holm p < α", "reading"]
    g = lambda v: fmt(v, F_DIGITS)  # noqa: E731
    rows = [[r["member"], fmt(r["n"]), g(r["mean"]), fmt_ci(r["t_ci"], F_DIGITS), fmt_ci(r["bootstrap_ci"], F_DIGITS),
             g(r["y_mean_over_delta"]), g(r["p"]), g(r["mc_se"]), g(r["p_holm"]),
             fmt(r["significant"]) if isinstance(r.get("significant"), bool) else "n/a", r["reading"]]
            for r in F["rows"]]
    tasks = sorted({r["task"] for r in F["rows"] if r.get("task")},
                   key=lambda t: TASK_ORDER.index(t) if t in TASK_ORDER else 9)
    mm = [l for l in margins_md({t: M[t] for t in tasks if t in (M or {})})] if M else []
    return ([f"Holm family size {F.get('holm_size')} (frozen; a member without an evaluable test enters as p = 1). "
             f"Numbers at {F_DIGITS} significant digits; 'Holm p < α' is the analysis' `significant` flag. Margins "
             "the readings use (from the analysis JSON):", ""] + (mm or ["- (no margins in the analysis JSON)"])
            + [""] + md_table(head, rows))


def _ci_md(rows: list[dict], first: str, extra: list[tuple[str, str]] = ()) -> list[str]:
    head = [first] + [h for h, _ in extra] + ["n pairs", "mean", "95% t-CI", "bootstrap CI", "d/δ", "CI flags"]
    body = [[r.get(first if first in r else "cell")] + [", ".join(r[k]) if isinstance(r.get(k), list) else fmt(r.get(k))
                                                       if not isinstance(r.get(k), str) else r[k] for _, k in extra]
            + [fmt(r["n"]), fmt(r["mean"]), fmt_ci(r["t_ci"]), fmt_ci(r["bootstrap_ci"]), fmt(r["y_mean_over_delta"]),
               r["ci_flags"]] for r in rows]
    return md_table(head, body)


def _metric_md(cm: dict, names: list[str], max_rows: int = MD_METRIC_ROWS) -> list[str]:
    """Long format (metric-major, preferred metrics first): cell | metric | value | interval | SE | n."""
    rows = []
    for n in names:
        for c in cm:
            v = cm[c].get(n)
            if not v:
                continue
            iv = f"[{fmt(v.get('lo'))}, {fmt(v.get('hi'))}] ({v.get('interval', 'lo/hi')})" if "lo" in v or "hi" in v else ""
            rows.append([c, n, fmt(v.get("value")), iv, fmt(v["se"]) if "se" in v else "",
                         fmt(int(v["n"])) if finite(v.get("n")) else ""])
    out = md_table(["cell", "metric", "value", "interval (source)", "SE", "n"], rows[:max_rows])
    if len(rows) > max_rows:
        out += ["", f"_{len(rows) - max_rows} more rows (all metrics) in report_data.json._"]
    return out


def render_markdown(D: dict) -> str:
    L: list[str] = []
    meta = D["analysis_meta"]
    runs = meta.get("runs") or {}
    L += ["# NP report tables (mechanical; no conclusions)", ""]
    L += [f"Analysis: `{D['inputs']['analysis']['path']}` (computed {meta.get('computed_utc')}, schema "
          f"{meta.get('schema')}). " + (f"**INTERIM**: {runs.get('terminal')}/{runs.get('frozen')} frozen "
                                       "runs terminal." if meta.get("interim") else
                                       f"{runs.get('terminal')}/{runs.get('frozen')} frozen runs terminal.")]
    L += [f"As preregistered: {fmt(meta.get('as_preregistered'))}; deviations recorded by the analysis: "
          f"{len(meta.get('deviations') or [])}."]
    for dv in (meta.get("deviations") or [])[:50]:
        L.append(f"- deviation: {dv}")
    ru = meta.get("rules") or {}
    L += ["", f"Rules (from the analysis JSON): alpha = {fmt(ru.get('alpha'))}, CI level {fmt(ru.get('ci_level'))}, "
              f"{ru.get('flips')} sign flips (seed {ru.get('signflip_seed')}), {ru.get('bootstrap_resamples')} bootstrap "
              f"resamples; significant = {ru.get('significant')}; equivalence = {ru.get('equivalence')}, with:", ""]
    L += margins_md(D.get("margins") or {}) or ["- (no margins in the analysis JSON)"]
    L += ["",
          "Readings: benefit / harm = Holm p < alpha with the sign of mean d (F2: positive / negative = sign of d(a) − "
          "d(b)); equivalent = paired-t CI inside the ±equivalence margin (= ±δ); large effect excluded = CI inside the "
          "preregistered ±large-effect margin (only where one is listed above; shown only when equivalence does not "
          "hold); otherwise inconclusive. The flags are the analysis' own, computed at full precision. CI-only rows "
          "carry CI flags. All numbers are copied from the input JSON files.", ""]
    for n in D["notes"]:
        L.append(f"- note: {n}")
    if D["notes"]:
        L.append("")

    # gates
    G = D.get("gates") or {}
    L += ["## Gates (Stage 0)", ""]
    if not G.get("source"):
        bad = [f"{k} {D['inputs'][k]['path']} unreadable ({D['inputs'][k]['error']})" for k in ("gates", "preregistration")
               if (D["inputs"].get(k) or {}).get("error")]
        L += ["_Skipped: no gates.json and no preregistration gates (--configs-root)"
              + (f"; {'; '.join(bad)}" if bad else "") + "._", ""]
    else:
        L += [f"Source: {G['source']}; complete = {fmt(G.get('complete'))}; computed {G.get('computed_utc')}.", ""]
        if G["G1_thresholds"]:
            L += ["### G1 thresholds", ""] + md_table(["task", "J_random", "A_ref", "normal (N at c=1)", "weak (W, Z)"],
                                                      [[t["task"], fmt(t["J_random"]), fmt(t["A_ref"]), fmt(t["normal"]),
                                                        fmt(t["weak"])] for t in G["G1_thresholds"]]) + [""]
        if G["G1_rows"]:
            L += ["### G1 learnability (median pilot AUC over seeds)", ""]
            L += md_table(["pilot", "gated", "rule", "threshold", "median AUC", "AUC by seed", "state"],
                          [[r["key"], fmt(r["gated"]), r["rule"] or "", fmt(r["threshold"]), fmt(r["median_auc"]),
                            ", ".join(f"s{s}: {fmt(v)}" for s, v in r["auc_by_seed"].items()), r["state"]]
                           for r in G["G1_rows"]]) + [""]
        if G["G1_tasks"]:
            L += ["### G1 per task (c = 1 resolution)", ""]
            L += md_table(["task", "c1 status", "c1 cap", "fallback required", "fallback cap", "c1 exploratory"],
                          [[t["task"], str(t["c1_status"]), fmt(t["c1_cap"]), fmt(t["fallback_required"]),
                            fmt(t["fallback_cap"]), fmt(t["c1_exploratory"])] for t in G["G1_tasks"]]) + [""]
        if G["G2_candidates"]:
            L += ["### G2 W manipulation check (candidates at c = 1)", ""]
            L += md_table(["task", "level", "S", "90% lower bound", "S(N)", "required S", "LB > 0", "S ≥ 2·max(S(N),0)",
                           "G1 pass", "pass", "why"],
                          [[r["task"], r["level"], fmt(r["S"]), fmt(r["lower_bound"]), fmt(r["S_N"]),
                            fmt(r["required_S"]), fmt(r["lower_bound_gt_0"]), fmt(r["S_ge_ratio_x_max_SN_0"]),
                            fmt(r["g1_pass"]), fmt(r["pass"]), r["why"] or ""] for r in G["G2_candidates"]]) + [""]
        if G["G2_S"]:
            L += ["### G2 S per pilot level (all levels; only c = 1 D1 / D2 gate)", ""]
            L += md_table(["pilot", "S", "lower bound", "q", "seeds", "checkpoints", "x = signed sqrt S",
                           "noise var ratio SC/off", "state"],
                          [[r["key"], fmt(r["S"]), fmt(r["lower_bound"]), fmt(r["lower_q"]), fmt(r["n_seeds"]),
                            fmt(r["n_checkpoints"]), fmt(r["x_signed_sqrt_S"]), fmt(r["noise_var_ratio_sc_over_base"]),
                            str(r["state"])] for r in G["G2_S"]]) + [""]
        if G["G3"]:
            ks = sorted({k for r in G["G3"] for k in (r["median_ratio_by_K"] or {})}, key=lambda k: int(k))
            L += ["### G3 Gaussian K (per lag, cap, algo)", ""]
            L += md_table(["key", "K", "flagged", "status", "threshold", "checkpoints"] + [f"median ratio K={k}" for k in ks],
                          [[r["key"], fmt(r["K"]), fmt(r["flagged"]), str(r["status"]), fmt(r["threshold"]),
                            fmt(r["n_checkpoints"])] + [fmt((r["median_ratio_by_K"] or {}).get(k)) for k in ks]
                           for r in G["G3"]]) + [""]
        if G["W"]:
            L += ["### W choice", ""] + md_table(["task", "W", "W passed", "W status"],
                                                 [[w["task"], str(w["W"]), fmt(w["W_passed"]), str(w["W_status"])]
                                                  for w in G["W"]]) + [""]
    if G.get("labels"):
        L += ["### Cell labels (preregistration)", ""]
        L += md_table(["cell", "label", "family", "declared family", "level", "cap", "K", "seeds", "reasons"],
                      [[c["cell"], str(c["label"]), str(c["family"] or "—"), str(c["declared_family"]), str(c["level"]),
                        fmt(c["cap"]), fmt(c["K"]) + (" (flagged)" if c["K_flagged"] else ""), fmt(c["n_seeds"]),
                        "; ".join(c["reasons"])] for c in G["labels"]]) + [""]
    else:
        L += ["_Cell labels skipped: no preregistration.json._", ""]

    # families
    M = D.get("margins") or {}
    L += ["## F1 primary (SC-on − SC-off, mean d)", ""] + _family_md(D["F1"], False, M) + [""]
    L += ["## F2 interactions (d(a) − d(b), seeds both cells share)", ""] + _family_md(D["F2"], True, M) + [""]
    L += ["## F3 other simple effects", ""] + _family_md(D["F3"], False, M) + [""]
    L += ["## Practical contrasts (CI only, no test)", ""]
    L += (_ci_md(D["practical"], "contrast", [("task", "task"), ("a label", "a_label"), ("b label", "b_label"),
                                               ("missing/failed seeds", "n_missing_or_failed")])
          if D["practical"] else ["_None in the analysis JSON._"]) + [""]
    L += ["## Exploratory cells (EXPLORATORY: CI only, no test, outside every family)", ""]
    L += (_ci_md(D["exploratory"]["cells"], "cell", [("task", "task"), ("reasons", "reasons")])
          if D["exploratory"]["cells"] else ["_No exploratory cells._"]) + [""]
    L += ["### Excluded interactions (EXPLORATORY: CI only)", ""]
    L += (_ci_md(D["exploratory"]["interactions"], "contrast", [("excluded because", "excluded_because")])
          if D["exploratory"]["interactions"] else ["_None._"]) + [""]

    # secondary
    S = D["secondary"]
    L += ["## Secondary endpoints (per cell, paired SC-on − SC-off, CI only)", ""]
    L += md_table(["cell", "label", "metric", "n pairs", "mean", "95% t-CI", "bootstrap CI", "CI flags"],
                  [[r["cell"], str(r["label"]), r["metric"], fmt(r["n"]), fmt(r["mean"]), fmt_ci(r["t_ci"]),
                    fmt_ci(r["bootstrap_ci"]), r["ci_flags"]] for r in S["metrics"]]) + [""]
    L += ["### Instability (final improvement over J_rand < ½ best interval improvement)", ""]
    L += md_table(["cell", "rate off (n)", "rate on (n)", "paired diff n", "paired diff mean", "95% t-CI"],
                  [[r["cell"], f"{fmt(r['rate_off'])} ({fmt(r['n_off'])})", f"{fmt(r['rate_on'])} ({fmt(r['n_on'])})",
                    fmt(r["diff_n"]), fmt(r["diff_mean"]), fmt_ci(r["diff_t_ci"])] for r in S["unstable"]]) + [""]

    # failures
    Fl = D["failures"]
    L += ["## Failures and worst-rank sensitivity", ""]
    au = Fl.get("audit") or {}
    L += [f"Run audit: {au.get('checked')} manifests checked, code-hash mismatches {len(au.get('code_hash_mismatch') or [])}, "
          f"config-hash mismatches {len(au.get('config_hash_mismatch') or [])} (frozen code hash {au.get('frozen_code_hash')}).", ""]
    L += md_table(["cell", "label", "arm", "planned", "complete & valid", "failed", "unfinished", "audit-invalid",
                   "pairs missing/failed"],
                  [[r["cell"], str(r["label"]), r["arm"], fmt(r["planned"]), fmt(r["complete_valid"]), fmt(r["failed"]),
                    fmt(r["unfinished"]), fmt(r["audit_invalid"]), fmt(r["pairs_missing_or_failed"])]
                   for r in Fl["counts"]]) + [""]
    L += ["### Worst-rank sensitivity (confirmatory F1 / F3 cells; failed run = worst rank)", ""]
    L += md_table(["cell", "n", "mean rank diff (on − off)", "failed on", "failed off", "p (MC sign-flip)", "MC SE"],
                  [[r["cell"], fmt(r["n"]), fmt(r["mean_rank_diff"]), fmt(r["failed_on"]), fmt(r["failed_off"]),
                    fmt(r["p"]), fmt(r["mc_se"])] for r in Fl["worst_rank"]]) + [""]

    # dose-response
    Dz = D["dose_response"]
    L += ["## Dose-response (descriptive, preregistered)", ""]
    if not Dz.get("cells"):
        L += [f"_Skipped: analysis dose-response status {Dz.get('status')!r} and no drift input._", ""]
    else:
        L += [f"Source: {Dz['source']}; drift file {Dz.get('drift_file')} (computed {Dz.get('drift_computed_utc')})."]
        if Dz.get("drift_input_matches_analysis") is not None:
            L += [f"--drift input computed_utc equals the analysis' drift file: {fmt(Dz['drift_input_matches_analysis'])}."]
        for k, name in (("spearman_x_y", "Spearman (x, y)"), ("spearman_x_abs_y", "Spearman (x, |y|)")):
            s = Dz.get(k)
            L += [f"- {name}: " + (f"rho = {fmt(s.get('rho'))}, p = {fmt(s.get('p'))}, n = {s.get('n')}" if s else
                                   "not in the analysis JSON")]
        L += [""] + md_table(["cell", "label", "x (signed sqrt S_off)", "y (mean d / δ)", "S_off", "var ratio (off arm)",
                              "var ratio (on arm)", "checkpoints (off)"],
                             [[c["cell"], str(c["label"]), fmt(c["x"]), fmt(c["y"]), fmt(c["S_off"]),
                               fmt(c["var_ratio_off"]), fmt(c["var_ratio_on"]), fmt(c["n_checkpoints_off"])]
                              for c in Dz["cells"]]) + [""]
    Dr = D.get("drift") or {}
    L += ["## Drift split per cell and arm (Stage 2 input)", ""]
    if not Dr:
        L += [_skip_line(D, "drift"), ""]
    else:
        pv = Dr["provenance"]
        L += [f"mode {pv.get('mode')}, checkpoints {pv.get('names')}, seeds per cell {pv.get('seeds_per_cell')}, computed "
              f"{pv.get('computed_utc')}, env steps {pv.get('env_steps')}"
              + (f", analysis code = frozen: {fmt(pv.get('analysis_code_equals_frozen'))}"
                 if "analysis_code_equals_frozen" in pv else "") + ".", ""]
        L += md_table(["cell", "arm", "S", "x", "noise var ratio SC/off", "sys·base / |base|²", "checkpoints", "seeds",
                       "episodes (median)", "skipped"],
                      [[r["cell"], r["arm"], fmt(r["S"]), fmt(r["x_signed_sqrt_S"]), fmt(r["noise_var_ratio_sc_over_base"]),
                        fmt(r["sys_dot_over_base_raw_sq"]), fmt(r["n_checkpoints"]), fmt(r["n_seeds"]),
                        fmt(r["episodes_median"]), ", ".join(f"{k}: {v}" for k, v in (r["skipped"] or {}).items())]
                       for r in Dr["rows"]]) + [""]

    for key, title in (("direction", "Direction diagnostic (Stage 2, exploratory)"),
                       ("persistence", "Persistence of the correction (Stage 2, exploratory)")):
        X = D.get(key) or {}
        L += [f"## {title}", ""]
        if not X.get("present"):
            L += [_skip_line(D, key), ""]
        elif not X.get("cells"):
            L += [f"_No per-cell scalars found in {X.get('path')}._", ""]
        else:
            L += [f"Source: `{X['path']}`; {len(X['cells'])} cells, {len(X['metrics'])} metrics; values copied from the "
                  "input (interval and its source key where the input has one).", ""]
            L += _metric_md(X["cells"], X["metrics"]) + [""]

    # resources
    R = D.get("resources") or {}
    L += ["## Resources and run states", ""]
    if not R.get("by_block"):
        L += ["_Skipped: no run directories under --results-root._", ""]
    else:
        L += ["Sums of each run's resources/session_*.json (flushed every update: a running run counts up to its last "
              "update); CPU-hours = Σ cpu_seconds / 3600; train / eval env steps = Σ train / eval transitions.", ""]
        L += md_table(["block", "runs", "states", "sessions", "train env steps", "eval env steps", "CPU-hours",
                       "wall-hours (sum)"],
                      [[b, fmt(v["runs"]), ", ".join(f"{k}: {n}" for k, n in sorted(v["states"].items())),
                        fmt(v["sessions"]), str(v["train_transitions"]), str(v["eval_transitions"]), fmt(v["cpu_hours"]),
                        fmt(v["wall_hours"])] for b, v in sorted(R["by_block"].items())]) + [""]
        if R.get("stage1_states"):
            L += [f"Frozen Stage 1 runs by state: {', '.join(f'{k}: {n}' for k, n in sorted(R['stage1_states'].items()))}.", ""]
            L += md_table(["cell", "states"], [[c, ", ".join(f"{k}: {n}" for k, n in sorted(v.items()))]
                                               for c, v in R["stage1_by_cell"].items()]) + [""]
        if R.get("offline"):
            L += ["Offline sessions (no env steps):", ""]
            L += md_table(["phase", "kind", "sessions", "CPU-hours", "wall seconds"],
                          [[o["phase"], o["kind"], fmt(o["sessions"]), fmt(o["cpu_hours"]), fmt(o["wall_seconds"])]
                           for o in R["offline"]]) + [""]

    L += _curves_md(D)
    L += ["## Figures", ""] + [f"- `{Path(f).name}`" for f in D["figures"]] + [""]
    return "\n".join(L)


def _skip_line(D: dict, key: str) -> str:
    pv = (D.get("inputs") or {}).get(key) or {}
    if pv.get("error"):
        return f"_Skipped: --{key} input {pv.get('path')} unreadable ({_md_escape(pv['error'])}); treated as absent._"
    if pv.get("path"):
        return f"_Skipped: --{key} input {pv.get('path')} does not exist._"
    return f"_Skipped: no --{key} input._"


def _curves_md(D: dict) -> list[str]:
    """The Stage 1 learning-curve pairing (which seeds the curves use vs the analysis' n pairs)."""
    P = (D.get("curves") or {}).get("stage1_pairing")
    L = ["## Learning curves (Stage 1, SC-off vs SC-on)", ""]
    if not P:
        why = (D.get("curves") or {}).get("skipped")
        return L + [f"_Skipped: {why}._" if why else "_Skipped._", ""]
    tags = (D.get("curves") or {}).get("stage1_tags") or {}
    L += ["Seeds = the analysis' complete pairs of the cell (simple_effects d_by_seed), the same seeds as the F-table n; "
          "a pair is dropped from both arms when either run is no longer complete, has no eval curve or another eval "
          "schedule.", ""]
    rows = []
    for c, p in P.items():
        out = [f"{e['seed']} ({e['why']})" for e in p["dropped"]] + [f"{e['seed']} ({e['reason']})" for e in p["excluded"]]
        rows.append([c, tags.get(c, ""), fmt(p["n_analysis"]) if p["n_analysis"] is not None else "n/a",
                     fmt(p["n_plotted"]), "; ".join(out), p["source"]])
    return L + md_table(["cell", "family", "n pairs (analysis)", "n plotted (each arm)", "pairs left out", "seed source"],
                        rows) + [""]


# ----------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------


def _pilot_figures(results_root: Path, fd: Path, add) -> dict:
    pc = curves_data(pilot_curve_groups(results_root))
    for t in sorted({g.split(".")[0] for g in pc}, key=lambda t: TASK_ORDER.index(t) if t in TASK_ORDER else 9):
        sub = {g: v for g, v in pc.items() if g.split(".")[0] == t}
        add(fig_curves(sub, fd / f"fig3_pilot_curves_{t}.png", f"{t}: Stage 0 pilots (SC-off), complete runs"),
            f"pilot curves {t}")
    return pc


def build_pilot_curves(results_root, out, log=print) -> dict:
    """Only the Stage 0 pilot learning curves (no analysis JSON needed): figures/fig3_pilot_curves_<task>.png and
    pilot_curves.json (per pilot config: n runs, schedule tags, mean env steps, mean and SE per point)."""
    out = Path(out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    figs: list[str] = []
    pc = _pilot_figures(Path(results_root), out / "figures", lambda p, what: figs.append(p) if p else None)
    write_json(out / "pilot_curves.json", {"schema": SCHEMA + "_pilot_curves", "results_root": str(results_root),
                                           "curves": pc, "figures": figs})
    log(f"pilot curves: {len(pc)} configs, {len(figs)} figures -> {out / 'figures'}")
    return {"curves": pc, "figures": figs}


def cell_tag(an: dict, cell: str) -> str:
    """"F1" / "F3" for a tested cell, else its label ("exploratory"); "not in the analysis" otherwise."""
    s = (an.get("simple_effects") or {}).get(cell)
    if not s:
        return "not in the analysis"
    return str(s.get("family")) if s.get("test") and s.get("family") else str(s.get("label") or "untested")


def build_report(analysis, out, configs_root=None, results_root=None, drift=None, direction=None, persistence=None,
                 curves: bool = True, pilot_curves: bool = False, allow_interim_curves: bool = False,
                 log=print) -> dict:
    """Write figures, report_tables.md and report_data.json into `out`; returns the report data.

    The Stage 1 learning curves (SC-off vs SC-on outcome trajectories) are drawn only when curves is True and,
    if the analysis is interim, allow_interim_curves is True as well (an interim look is never the default)."""
    out = Path(out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    I = load_inputs(analysis, configs_root, results_root, drift, direction, persistence)
    an, pre, gates, man = I["analysis"], I["preregistration"], I["gates"], I["run_manifest"]
    notes: list[str] = []
    for k in ("gates", "preregistration", "run_manifest", "drift", "direction", "persistence"):
        pv = I["provenance"][k]
        if pv["error"]:
            notes.append(f"{k}: {pv['path']} unreadable ({pv['error']}); treated as absent")
        elif not pv["present"]:
            notes.append(f"{k}: not given" if pv["path"] is None else f"{k}: {pv['path']} does not exist")
    D: dict = {"schema": SCHEMA, "inputs": I["provenance"],
               "analysis_meta": {k: an.get(k) for k in ("schema", "computed_utc", "preregistration_frozen_utc",
                                                         "as_preregistered", "deviations", "interim", "runs", "rules")},
               "notes": notes}
    D["margins"] = margins(an, pre)
    D["gates"] = gates_tables(gates, pre)
    D["F1"], D["F2"], D["F3"] = (family_rows(an, f) for f in ("F1", "F2", "F3"))
    D["practical"] = practical_rows(an)
    D["exploratory"] = ci_only_rows(an)
    D["secondary"] = secondary_rows(an)
    D["failures"] = failure_rows(an)
    D["dose_response"] = dose_table(an, I["drift"])
    D["drift"] = drift_rows(I["drift"], pre)
    for key, prefer in (("direction", PREFER_DIRECTION), ("persistence", PREFER_PERSISTENCE)):
        obj = I[key]
        cm = cell_metrics(obj) if obj is not None else {}
        D[key] = {"present": obj is not None, "path": I["provenance"][key]["path"],
                  "error": I["provenance"][key]["error"], "cells": cm, "metrics": _metric_order(cm, prefer)}
    D["resources"] = resources_table(I["results_root"], man)
    figs: list[str] = []
    fd = out / "figures"

    def add(p, what: str):
        if p:
            figs.append(p)
        else:
            notes.append(f"figure {what}: nothing to plot")

    add(fig_forest(an, pre, fd / "fig1_forest.png"), "forest")
    add(fig_contrasts(an, pre, fd / "fig2_interactions.png", "interactions"), "interactions")
    add(fig_contrasts(an, pre, fd / "fig2b_practical.png", "practical"), "practical contrasts")
    D["curves"] = {}
    banner = interim_text(an)
    skip = None
    if not curves:
        skip = "learning curves: disabled (--no-curves)"
    elif an.get("interim") and not allow_interim_curves:
        skip = ("learning curves: not drawn because the analysis is interim (an interim look at the SC-off vs SC-on "
                "outcomes; pass --allow-interim-curves to draw them anyway)")
    elif man is None or not I["provenance"]["runs_dir_present"]:
        skip = "learning curves: skipped (needs run_manifest.json and <results>/runs)"
    if skip:
        notes.append(skip)
        D["curves"]["skipped"] = skip
    else:
        groups = stage1_curve_groups(I["results_root"], man, pre, an)
        cd, pairing = stage1_curves_data(groups)
        tags = {c: cell_tag(an, c) for c in cd}
        D["curves"].update(stage1=cd, stage1_pairing=pairing, stage1_tags=tags)
        if any(p["n_analysis"] is None for p in pairing.values()):
            notes.append("learning curves: cells not in the analysis JSON use the live run states: "
                         + ", ".join(f"{c} ({p['source']})" for c, p in pairing.items() if p["n_analysis"] is None))
        short = [f"{c}: {p['n_plotted']} of {p['n_analysis']}" for c, p in pairing.items()
                 if p["n_analysis"] is not None and p["n_plotted"] != p["n_analysis"]]
        if short:
            notes.append("learning curves: fewer pairs plotted than the analysis has (see the learning-curve table): "
                         + "; ".join(short))
        for t in _tasks(an) or sorted({c.split(".")[0] for c in cd}):
            sub = {c: v for c, v in cd.items() if c.split(".")[0] == t}
            if sub:
                add(fig_curves(sub, fd / f"fig3_curves_{t}.png", f"{t}: SC-off vs SC-on, the analysis' complete pairs",
                               panel_tags=tags, interim=banner), f"curves {t}")
    if pilot_curves:
        if not I["provenance"]["runs_dir_present"]:
            notes.append("pilot curves: skipped (no <results>/runs)")
        else:
            D["curves"]["pilot"] = _pilot_figures(I["results_root"], fd, add)
    if D["dose_response"]["cells"]:
        add(fig_dose(D["dose_response"], fd / "fig4_dose_response.png", interim=banner), "dose-response")
    else:
        notes.append(f"dose-response figure: skipped (analysis status {D['dose_response']['status']!r}, no drift input)")
    for key, title, name, prefer in (("direction", "direction diagnostic per cell", "fig5_direction.png",
                                      PREFER_DIRECTION),
                                     ("persistence", "persistence of the correction per cell", "fig6_persistence.png",
                                      PREFER_PERSISTENCE)):
        if not D[key]["present"]:
            continue
        p, shown = fig_metric_bars(D[key]["cells"], fd / name, title, prefer)
        D[key]["plotted_metrics"] = shown
        add(p, key)
    D["figures"] = figs
    md = render_markdown(D)
    (out / "report_tables.md").write_text(md)
    write_json(out / "report_data.json", D)
    log(f"report: {len(figs)} figures, tables -> {out / 'report_tables.md'}, data -> {out / 'report_data.json'}")
    return D
