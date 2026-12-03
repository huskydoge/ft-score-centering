#!/usr/bin/env python
"""Figures for the consolidated control evidence (LunarLander-v3 / Hopper-v5).

Inputs: results/consolidated/control_cells.json (schema control_evidence_v1, written by
scripts/consolidate/control_evidence.py) for EVERY number shown, plus the raw eval.jsonl files of four cells for the
learning curves of fig_speed_vs_final_curves only (the run directories are the cells' `source_glob`s; the script
checks that the glob finds exactly the complete, audited runs counted in the JSON).  No statistic is recomputed: CIs,
arm means, normalised scores and labels are read from the JSON.

Outputs (results/consolidated/figures/): fig_lr_one_scale, fig_lr_arms, fig_endpoints_forest,
fig_speed_vs_final_curves (.pdf and .png at 200 dpi), fig_speed_vs_final_curves_data.json (the plotted mean curves),
captions.md is written by hand next to them, except its X4 status block, which this script regenerates.

One scale: effects are d_pct = 100 d / G_task and arm scores 100 (value - J_random) / G_task, with
G_task = median fresh-PPO AUC - J_random (Lunar 359.8, Hopper 1130.2; = 20 delta); the equivalence band is +-5 %
(= +-delta).

Evidence encoding (all figures): filled marker = pre-registered estimate on the large confirmatory seed sets
([C], [P], or the pre-registered CI-only [D] secondaries); half-filled = exploratory or post hoc estimate on a large
confirm-eval seed set (X3a, X1, the c = 1 Z cells); open = 10-seed lr sweep on the tuning eval ([E] / [PH]);
filled star with a white rim = X4 (pre-registered follow-up [P], seeds 1000-1039, confirm eval).  While X4 is interim
(control_cells.json x4.interim) every figure carries an orange INTERIM mark, and the generated X4 status block of
captions.md (between the X4-STATUS markers) says so.  fig_speed_vs_final_curves panels (d), (e) average the raw
eval.jsonl of the complete X4 runs listed in x4.arms.*.seeds_complete_valid.

Style: the midway report's (serif XCharter via pgf + pdflatex when available, size 8-9, SC-on #0072B2,
SC-off #777777, grid #dddddd).  Width 6.5 in.

Usage: OMP_NUM_THREADS=1 .venv/bin/python scripts/consolidate/control_figures.py
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sc_rl.followup.analysis import curve  # noqa: E402  (frozen eval-curve extractor)
from sc_rl.utils import read_jsonl  # noqa: E402

CELLS_JSON = ROOT / "results" / "consolidated" / "control_cells.json"
OUT_DIR = ROOT / "results" / "consolidated" / "figures"

W = 6.5  # figure width, inches (full text width)
C_ON, C_OFF = "#0072B2", "#777777"
GRID = "#dddddd"
BAND = "#ececec"
REF = "#9a9a9a"
TASK_COLOR = {"hopper": "#000000", "lunar": "#AA4499"}
TASK_MARKER = {"hopper": "o", "lunar": "s"}
TASK_NAME = {"hopper": "Hopper", "lunar": "LunarLander"}
ENDPOINTS = ("undisc_auc", "final_return", "det_final_return")
PREREG = {"C", "P", "D"}
SWEEP_LRS = [2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3]
SWEEP_TICKLABELS = ["0.25", "0.5", "1", "2", "4", "8"]


# ----------------------------------------------------------------------------------------------- style

def latex_available() -> bool:
    if not shutil.which("pdflatex") or not shutil.which("kpsewhich"):
        return False
    for name in ("XCharter.sty", "xcharter.sty"):
        try:
            r = subprocess.run(["kpsewhich", name], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            continue
        if r.returncode == 0 and r.stdout.strip():
            return True
    return False


USE_PGF = False
PCT = "%"


def setup_style(force_plain: bool = False) -> None:
    global USE_PGF, PCT
    import matplotlib
    USE_PGF = (not force_plain) and latex_available()
    if USE_PGF:
        matplotlib.use("pgf")
        PCT = r"\%"
    else:
        matplotlib.use("Agg")
        PCT = "%"
    import matplotlib.pyplot as plt
    rc = {
        "font.family": "serif", "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
        "axes.titlelocation": "left", "axes.titlepad": 4,
        "axes.edgecolor": "#444444", "xtick.color": "#444444", "ytick.color": "#444444",
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.columnspacing": 1.2,
        "errorbar.capsize": 0, "lines.markeredgewidth": 0.9,
        "savefig.dpi": 200, "pdf.fonttype": 42,
    }
    if USE_PGF:
        rc.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "text.usetex": False,
                   "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{XCharter}\usepackage{amsmath}"})
    else:
        rc.update({"font.serif": ["XCharter", "Bitstream Charter", "Charter", "STIXGeneral", "DejaVu Serif"],
                   "mathtext.fontset": "stix"})
    plt.rcParams.update(rc)


def save(fig, out_dir: Path, name: str) -> list[Path]:
    out = []
    for ext in ("pdf", "png"):
        p = out_dir / f"{name}.{ext}"
        kw = {"dpi": 200} if ext == "png" else {}
        fig.savefig(p, **kw)
        out.append(p)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------------------------- data access

def load_cells(path: Path = CELLS_JSON) -> dict:
    res = json.loads(Path(path).read_text())
    if res.get("schema") != "control_evidence_v1":
        raise SystemExit(f"unexpected schema in {path}: {res.get('schema')}")
    return res


def cell_map(res: dict) -> dict:
    return {c["id"]: c for c in res["cells"]}


def fill_kind(label: str, eval_set: str) -> str:
    """Marker fill for an estimate: 'filled' (pre-registered [C]/[P]/[D]), 'half' (exploratory/post hoc on a large
    confirm-eval seed set), 'open' (exploratory/post hoc 10-seed sweep on the tuning eval)."""
    if label in PREREG:
        return "filled"
    if label in ("E", "PH"):
        return "half" if eval_set == "confirm" else "open"
    raise ValueError(f"unknown label {label!r}")


def marker_kw(kind: str, color: str, marker: str, ms: float = 5.0) -> dict:
    kw = {"marker": marker, "markersize": ms, "markeredgecolor": color, "color": color, "linestyle": "none"}
    if kind == "filled":
        kw.update(markerfacecolor=color)
    elif kind == "half":
        kw.update(markerfacecolor=color, fillstyle="left", markerfacecoloralt="white")
    elif kind == "open":
        kw.update(markerfacecolor="white")
    else:
        raise ValueError(kind)
    return kw


def lx(lr: float) -> float:
    return math.log2(lr)


def lr_points(res: dict) -> list[dict]:
    """Every paired SC effect plotted against lr in fig_lr_one_scale, from lr_tables (sweep + large-n rows)."""
    pts = []
    for task in ("hopper", "lunar"):
        T = res["lr_tables"][task]
        for r in T["sweep_rows"]:
            for ep in ENDPOINTS:
                e = r[f"{ep}_d_pct"]
                pts.append({"task": task, "lr": r["lr"], "kind_row": "sweep", "cell": r["cell"], "endpoint": ep,
                            "n": r["n_pairs"], "eval_set": r["eval_set"], "label": e["label"],
                            "mean": e["mean"], "ci": e["t_ci"], "fill": fill_kind(e["label"], r["eval_set"])})
        for r in T["large_n_rows"]:
            if "undisc_auc_d_pct" not in r:  # arm-only rows (lr follow-up, different lrs per arm)
                continue
            for ep in ENDPOINTS:
                e = r[f"{ep}_d_pct"]
                pts.append({"task": task, "lr": r["lr"], "kind_row": "large", "cell": r["cell"], "endpoint": ep,
                            "n": r["n_pairs"], "eval_set": r["eval_set"], "label": e["label"],
                            "mean": e["mean"], "ci": e["t_ci"], "fill": fill_kind(e["label"], r["eval_set"])})
    return pts


# ----------------------------------------------------------------------------------------------- X4 helpers

X4_TESTS = ("H1", "H2", "H3", "S1")
X4_MARKER, X4_MS = "*", 11.5
INTERIM_COLOR = "#D55E00"


def x4_kw(color: str, ms: float = X4_MS, hollow: bool = False) -> dict:
    """X4 (pre-registered follow-up, seeds 1000-1039, confirm eval): filled star with a white rim, so it stands out
    from the circles / squares / diamonds of the other studies.  hollow=True: white face, coloured rim (used for the
    SC-off 1e-3 arm in fig_speed_vs_final_curves (d), to match its dashed curve)."""
    if hollow:
        return {"marker": X4_MARKER, "markersize": ms, "markerfacecolor": "white", "markeredgecolor": color,
                "markeredgewidth": 0.9, "color": color, "linestyle": "none"}
    return {"marker": X4_MARKER, "markersize": ms, "markerfacecolor": color, "markeredgecolor": "white",
            "markeredgewidth": 0.5, "color": color, "linestyle": "none"}


def x4_mark(ax, x: float, m: float, lo: float, hi: float, color: str, ms: float = 6.0, cap: float = 2.5,
            lw: float = 1.3, horizontal: bool = False, hollow: bool = False, z: float = 4.0) -> None:
    """X4 point: a small star over its interval, with end caps drawn ABOVE the star, so the interval ends stay
    readable when the interval is barely longer than the marker (the earlier 10-pt stars hid the Lunar CIs).
    Vertical interval at x (lo..hi in y), or, if horizontal, lo..hi in x at height m (the point at x)."""
    if horizontal:
        xs, ys, cm = [lo, hi], [m, m], "|"
    else:
        xs, ys, cm = [x, x], [lo, hi], "_"
    ax.plot(xs, ys, color=color, lw=lw, zorder=z - 0.5, solid_capstyle="butt")
    ax.plot([x], [m], zorder=z, **x4_kw(color, ms, hollow))
    ax.plot(xs, ys, linestyle="none", marker=cm, markersize=2 * cap, markeredgewidth=lw, color=color,
            zorder=z + 0.5)


def x4_cells_by_test(res: dict) -> dict:
    """{'H1': cell, ...} for the X4 cells present in the JSON (a cell with < 3 complete pairs is absent)."""
    return {c["x4"]["test"]: c for c in res["cells"] if c.get("group") == "x4"}


def x4_n_text(res: dict) -> str:
    """'$n$ = 40' when every X4 cell has its 40 pairs, else e.g. '$n$ = 34-35 of 40'."""
    ns = sorted({c["n_pairs"] for c in x4_cells_by_test(res).values()})
    if not ns:
        return "$n$ = 0 of 40"
    if ns == [40]:
        return "$n$ = 40"
    return f"$n$ = {ns[0]}" + (f"$-${ns[-1]}" if len(ns) > 1 else "") + " of 40"


def x4_arm_n_text(res: dict) -> str:
    """'$n$ = 40' when every plotted X4 arm has its 40 runs, else e.g. '$n$ = 34-36 of 40'."""
    ns = sorted({a["complete_valid"] for a in res.get("x4", {}).get("arms", {}).values() if a["complete_valid"]})
    if not ns:
        return "$n$ = 0 of 40"
    if ns == [40]:
        return "$n$ = 40"
    return f"$n$ = {ns[0]}" + (f"$-${ns[-1]}" if len(ns) > 1 else "") + " of 40"


def x4_interim(res: dict) -> bool:
    return bool(res.get("x4", {}).get("interim"))


def mark_interim(fig, res: dict, x: float = 0.997, y: float = 0.997, ha: str = "right", va: str = "top") -> None:
    """Loud corner mark while any X4 run is not terminal."""
    if not x4_interim(res):
        return
    rs = res["x4"]["run_status"]
    fig.text(x, y, f"INTERIM: X4 {rs['complete']}/{rs['planned']} runs complete",
             ha=ha, va=va, fontsize=7.5, fontweight="bold", color=INTERIM_COLOR,
             bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor=INTERIM_COLOR, lw=0.8))


def x4_points(res: dict) -> list[dict]:
    """X4 effects shown in fig_lr_one_scale: H2 (Lunar 4e-3) and H3 (Hopper 2e-3) at their lr, H1 in the
    'house-rule' column (each arm at the lr the frozen house rule chose for it).  Read from the X4 cells of
    control_cells.json."""
    pts = []
    for t, c in x4_cells_by_test(res).items():
        if t == "S1":
            continue
        for ep in ENDPOINTS:
            e = endpoint_pct(c, ep)
            pts.append({"test": t, "task": c["task"], "lr": c["lr"]["on"] if t != "H1" else None, "cell": c["id"],
                        "endpoint": ep, "n": e["n"], "label": e["label"], "mean": e["mean"], "ci": e["ci"],
                        "interim": bool(c.get("interim"))})
    return pts


def endpoint_pct(cell: dict, ep: str) -> dict:
    e = cell["endpoints"][ep]
    return {"mean": e["pct"]["mean"], "ci": e["pct"]["t_ci"], "label": e["label"], "n": e["n_pairs"]}


def arm_norm(cell: dict, ep: str, arm: str) -> tuple[float, float]:
    a = cell["endpoints"][ep]["arms"][arm]
    return a["norm_score"], a["norm_score_se"]


# ----------------------------------------------------------------------------------------------- F1

TUNED_ID = "lr.hopper.tis_gae.L4.c1.N.off5e-4.on1e-3"


def fig_lr_one_scale(res: dict, out_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    cm = cell_map(res)
    pts = lr_points(res)
    xpts = x4_points(res)
    tuned = cm[TUNED_ID]
    x_tuned = lx(8e-3) + 1.25
    dx_tuned = {"hopper": -0.2, "lunar": +0.22}          # Hopper lr follow-up [P] | Lunar X4 H1 [P]
    x_sep = lx(8e-3) + 0.6
    off = {("hopper", "sweep"): -0.09, ("lunar", "sweep"): +0.09,
           ("hopper", "large"): -0.34, ("lunar", "large"): +0.34}
    x4_dx = {"hopper": -0.30, "lunar": -0.30}     # X4 H3 / H2 just LEFT of their lr tick (log2: x 0.81)

    # 3.42 in tall: the two-line 'house-/rule' tick label needs one more text line under the panels
    fig = plt.figure(figsize=(W, 3.42))
    left, right, bottom, top, gap = 0.083, 0.995, 0.377, 0.885, 0.058
    pw = (right - left - 2 * gap) / 3
    titles = {"undisc_auc": "(a) AUC (learning speed)", "final_return": "(b) Final return (stochastic)",
              "det_final_return": "(c) Final return (deterministic)"}
    axes = []
    for i, ep in enumerate(ENDPOINTS):
        ax = fig.add_axes([left + i * (pw + gap), bottom, pw, top - bottom])
        axes.append(ax)
        ax.axhspan(-5, 5, color=BAND, zorder=0, lw=0)
        ax.axhline(0, color=REF, lw=0.7, zorder=1)
        ax.axvline(x_sep, color=REF, lw=0.6, ls=(0, (2, 2)), zorder=1)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ys = []
        for p in (q for q in pts if q["endpoint"] == ep):
            x = lx(p["lr"]) + off[(p["task"], p["kind_row"])]
            lo, hi = p["ci"]
            col = TASK_COLOR[p["task"]]
            ms = 4.4 if p["kind_row"] == "sweep" else 6.0
            ax.plot([x, x], [lo, hi], color=col, lw=0.8 if p["kind_row"] == "sweep" else 1.1,
                    zorder=2, solid_capstyle="butt")
            ax.plot([x], [p["mean"]], zorder=3, **marker_kw(p["fill"], col, TASK_MARKER[p["task"]], ms))
            ys += [lo, hi]
        # sweep means joined by a thin line per task (only the 10-seed sweep; large-n points stand alone)
        for task in ("hopper", "lunar"):
            sw = sorted((q for q in pts if q["endpoint"] == ep and q["task"] == task and q["kind_row"] == "sweep"),
                        key=lambda q: q["lr"])
            ax.plot([lx(q["lr"]) + off[(task, "sweep")] for q in sw], [q["mean"] for q in sw],
                    color=TASK_COLOR[task], lw=0.5, alpha=0.55, zorder=1.5)
        e = endpoint_pct(tuned, ep)
        col = TASK_COLOR["hopper"]
        xt = x_tuned + dx_tuned["hopper"]
        ax.plot([xt, xt], e["ci"], color=col, lw=1.1, zorder=2)
        ax.plot([xt], [e["mean"]], zorder=3, **marker_kw(fill_kind(e["label"], "confirm"), col, "o", 6.0))
        ys += list(e["ci"])
        # X4 [P]: H2 (Lunar 4e-3) and H3 (Hopper 2e-3) at their lr, H1 (Lunar, per-arm house-rule lr) in the
        # 'house-rule' column
        for p in (q for q in xpts if q["endpoint"] == ep):
            col = TASK_COLOR[p["task"]]
            x = ((x_tuned + dx_tuned["lunar"]) if p["test"] == "H1"
                 else lx(p["lr"]) + x4_dx[p["task"]])
            x4_mark(ax, x, p["mean"], p["ci"][0], p["ci"][1], col, ms=7.0, cap=2.6, lw=1.3)
            ys += list(p["ci"])
        lo, hi = min(ys), max(ys)
        pad = 0.06 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlim(lx(2.5e-4) - 0.55, x_tuned + 0.62)
        ax.set_xticks([lx(v) for v in SWEEP_LRS] + [x_tuned])
        ax.set_xticklabels(SWEEP_TICKLABELS + ["house-\nrule"])
        ax.set_title(titles[ep])
        if i == 0:
            ax.set_ylabel(f"SC effect $d$ ({PCT} of PPO$-$random gap)")
        ax.set_xlabel(r"actor learning rate ($\times 10^{-3}$)", labelpad=2)

    # legend (proxy artists), two rows under the panels
    g = "#555555"
    h = [
        Line2D([], [], **marker_kw("filled", TASK_COLOR["hopper"], "o", 6)),
        Line2D([], [], **marker_kw("filled", TASK_COLOR["lunar"], "s", 6)),
        Line2D([], [], **marker_kw("open", g, "o", 6)),
        Line2D([], [], **marker_kw("filled", g, "o", 6)),
        Line2D([], [], **marker_kw("half", g, "o", 6)),
        Patch(facecolor=BAND, edgecolor="none"),
        Line2D([], [], **x4_kw(g, 9.0)),
    ]
    labs = [
        "Hopper", "LunarLander",
        "10-seed lr sweep (seeds 0-9, tuning eval): [E]/[PH]",
        "pre-registered, $n$ = 200 (Hopper) / 80 (Lunar): [C] AUC, [D] finals; [P] house-rule",
        "X3a, $n$ = 200, confirm eval, exploratory: [E]",
        f"equivalence band $\\pm$5{PCT} ($=\\pm\\delta$)",
        f"X4 [P], {x4_n_text(res)} (seeds 1000-1039, confirm eval): H2 Lunar 4e-3, H3 Hopper 2e-3, "
        "H1 Lunar house-rule",
    ]
    order = [0, 1, 5, 2, 3, 4]
    leg = fig.legend([h[i] for i in order], [labs[i] for i in order], loc="lower left", bbox_to_anchor=(0.0, 0.075),
                     ncol=2, frameon=False, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.2,
                     labelspacing=0.25)
    fig.add_artist(leg)
    fig.legend([h[6]], [labs[6]], loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=1, frameon=False,
               handletextpad=0.4, borderaxespad=0.2)
    mark_interim(fig, res)
    return save(fig, out_dir, "fig_lr_one_scale")


# ----------------------------------------------------------------------------------------------- F2

def fig_lr_arms(res: dict, out_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.transforms import offset_copy

    cols = [("undisc_auc", "AUC"), ("det_final_return", "Deterministic final return")]
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.6))
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.08, top=0.80, wspace=0.2, hspace=0.42)
    arm_col = {"off": C_OFF, "on": C_ON}
    arm_dx = {"off": -0.045, "on": 0.045}
    for r, task in enumerate(("hopper", "lunar")):
        T = res["lr_tables"][task]
        rows = sorted(T["sweep_rows"], key=lambda q: q["lr"])
        for c, (ep, name) in enumerate(cols):
            ax = axes[r, c]
            ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
            ax.set_axisbelow(True)
            ax.axhline(0, color=REF, lw=0.6, zorder=1)
            ax.axhline(100, color=REF, lw=0.6, ls=(0, (2, 2)), zorder=1)
            ys = [0.0, 100.0]
            best_lrs = {arm: T["best_in_sweep"][f"{arm}|{ep}"]["best_lr"] for arm in ("off", "on")}
            for arm in ("off", "on"):
                xs = [lx(q["lr"]) + arm_dx[arm] for q in rows]
                m = [q[f"{ep}_{arm}"]["norm_score"] for q in rows]
                s = [q[f"{ep}_{arm}"]["norm_score_se"] for q in rows]
                ax.plot(xs, m, color=arm_col[arm], lw=1.0, zorder=2)
                ax.errorbar(xs, m, yerr=s, ecolor=arm_col[arm], elinewidth=0.8, zorder=3,
                            **marker_kw("open", arm_col[arm], "o", 4.5))
                ys += [a - b for a, b in zip(m, s)] + [a + b for a, b in zip(m, s)]
                # best lr of this arm in the sweep: a caret 5 pt above the higher of the two arms' SE bars at that
                # lr (so it never covers the other arm's point or bar); when both arms peak at the same lr the
                # SC-on caret sits 7 pt above the SC-off one
                best = best_lrs[arm]
                q = next(q for q in rows if q["lr"] == best)
                top_y = max(q[f"{ep}_{a}"]["norm_score"] + q[f"{ep}_{a}"]["norm_score_se"] for a in ("off", "on"))
                dy = 5 + (7 if arm == "on" and best_lrs["off"] == best else 0)
                tr = offset_copy(ax.transData, fig=fig, x=0, y=dy, units="points")
                ax.plot([lx(best) + arm_dx[arm]], [top_y], marker="v", markersize=5, color=arm_col[arm],
                        linestyle="none", zorder=4, transform=tr, clip_on=False)
                # lr chosen by the frozen lr-pilot rule (Hopper AUC only; may differ from the highest mean)
                if ep == "undisc_auc" and "frozen_selection" in T:
                    ch = T["frozen_selection"]["arms"][arm]["recomputed_chosen_lr"]
                    qc = next(q for q in rows if q["lr"] == ch)
                    # written near the bottom of the panel, under the chosen lr, clear of the curves
                    ax.text(lx(ch) + arm_dx[arm], 0.10, "lr*", color=arm_col[arm], fontsize=7, ha="center",
                            va="bottom", transform=ax.get_xaxis_transform(), zorder=4)
            # large-n arm means (other seed sets, confirm eval), to the right of their lr
            for q in T["large_n_rows"]:
                arm_only = q["kind"].startswith("large-n arm only")
                dx = 0.40 if arm_only else 0.25
                for arm in ("off", "on"):
                    key = f"{ep}_{arm}"
                    if key not in q:
                        continue
                    lab = q["label_paired"] if arm_only else q[f"{ep}_d_pct"]["label"]
                    m, s = q[key]["norm_score"], q[key]["norm_score_se"]
                    ax.errorbar([lx(q["lr"]) + dx + arm_dx[arm]], [m], yerr=[s], ecolor=arm_col[arm],
                                elinewidth=0.8, zorder=3, **marker_kw(fill_kind(lab, "confirm"), arm_col[arm], "D", 3.8))
                    ys += [m - s, m + s]
            # X4 arm means [P] (seeds 1000-1039, confirm eval): stars LEFT of their lr
            for q in T.get("x4_rows", []):
                for arm in ("off", "on"):
                    key = f"{ep}_{arm}"
                    if key not in q or q[key]["norm_score"] is None:
                        continue
                    m, s = q[key]["norm_score"], q[key]["norm_score_se"]
                    xq = lx(q["lr"]) - 0.22         # just left of its lr tick (x 0.86), both arms alike
                    x4_mark(ax, xq, m, m - s, m + s, arm_col[arm], ms=7.5, cap=2.4, lw=1.1)
                    ys += [m - s, m + s]
            lo, hi = min(ys), max(ys)
            pad = 0.07 * (hi - lo)
            ax.set_ylim(lo - pad, hi + 1.9 * pad)
            lrs = [q["lr"] for q in rows]
            ax.set_xlim(lx(min(lrs)) - 0.4, lx(max(lrs)) + 0.55)
            ax.set_xticks([lx(v) for v in lrs])
            ax.set_xticklabels([SWEEP_TICKLABELS[SWEEP_LRS.index(v)] for v in lrs])
            ax.set_title(f"({'abcd'[2 * r + c]}) {TASK_NAME[task]}: {name}")
            if c == 0:
                ax.set_ylabel(f"arm score ({PCT} of PPO$-$random gap)")
                # 2 pt above its dashed line, so the line does not run through the text
                ax.text(0.99, 100, "100 = PPO median AUC", ha="right", va="bottom", fontsize=7, color="#666666",
                        transform=offset_copy(ax.get_yaxis_transform(), fig=fig, x=0, y=2, units="points"))
            if r == 1:
                ax.set_xlabel(r"actor learning rate ($\times 10^{-3}$)", labelpad=2)
    line_kw = lambda col: {k: v for k, v in marker_kw("open", col, "o", 4.5).items() if k not in ("linestyle", "color")}
    h = [Line2D([], [], color=C_OFF, lw=1.0, **line_kw(C_OFF)),
         Line2D([], [], color=C_ON, lw=1.0, **line_kw(C_ON)),
         Line2D([], [], marker="v", color="#555555", linestyle="none", markersize=5),
         Line2D([], [], **marker_kw("filled", "#555555", "D", 3.8)),
         Line2D([], [], **marker_kw("half", "#555555", "D", 3.8)),
         Line2D([], [], marker=r"$\mathrm{lr}^{*}$", color="#555555", linestyle="none", markersize=7),
         Line2D([], [], **x4_kw("#555555", 8.5))]
    labs = ["SC-off, 10-seed sweep (mean $\\pm$ SE)", "SC-on, 10-seed sweep (mean $\\pm$ SE)",
            "highest-mean lr in the sweep",
            "large-$n$ arm, pre-registered: [C]/[D]/[P]", "large-$n$ arm, X3a: [E]",
            "frozen lr-pilot pick [P]",
            f"X4 arm [P], {x4_arm_n_text(res)}, seeds 1000-1039, confirm eval (left of its lr)"]
    order = [0, 1, 3, 4, 2, 5]
    leg = fig.legend([h[i] for i in order], [labs[i] for i in order], loc="upper left", bbox_to_anchor=(0.01, 1.0),
                     ncol=3, frameon=False, handletextpad=0.4, columnspacing=1.2, labelspacing=0.3)
    fig.add_artist(leg)
    fig.legend([h[6]], [labs[6]], loc="upper left", bbox_to_anchor=(0.01, 0.905), frameon=False,
               handletextpad=0.4)
    mark_interim(fig, res, 0.99, 0.893)
    return save(fig, out_dir, "fig_lr_arms")


# ----------------------------------------------------------------------------------------------- F3

X4_IDS = {"H1": "x4.H1.lunar.tis_gae.L16.c1.N.on4e-3.off1e-3", "H2": "x4.H2.lunar.tis_gae.L16.c1.N.on4e-3.off4e-3",
          "H3": "x4.H3.hopper.tis_gae.L4.c1.N.K16.on2e-3.off2e-3", "S1": "x4.S1.lunar.tis_gae.L16.c1.N.on4e-3.off2e-3"}
FOREST_ROWS = [
    ("C", "[C] Confirmatory (finals: [D])", [
        ("np.hopper.tis_gae.L4.c1.N", "Hopper TIS  L4 c1 N", "F1"),
        ("np.lunar.tis_gae.L16.c1.N", "Lunar TIS  L16 c1 N", "F1"),
        ("np.hopper.tis_gae.L4.c1.W", "Hopper TIS  L4 c1 W", "F3"),
        ("np.hopper.tis_gae.L4.c2.N", "Hopper TIS  L4 c2 N", "F3"),
        ("np.hopper.tis_gae.L16.c2.N", "Hopper TIS  L16 c2 N", "F3"),
        ("np.hopper.vtrace.L4.c1.N", "Hopper V-trace  L4 c1 N", "F3"),
        ("np.lunar.tis_gae.L16.c1.W", "Lunar TIS  L16 c1 W", "F3"),
        ("np.lunar.tis_gae.L16.c2.N", "Lunar TIS  L16 c2 N", "F3"),
        ("np.lunar.tis_gae.L16.c2.W", "Lunar TIS  L16 c2 W", "F3"),
        ("np.lunar.tis_gae.L16.c2.Z", "Lunar TIS  L16 c2 Z", "F3"),
        ("np.lunar.vtrace.L16.c1.N", "Lunar V-trace  L16 c1 N", "F3"),
    ]),
    ("P", "[P] Pre-registered follow-ups", [
        (TUNED_ID, "Hopper TIS  L4 c1 N, house-rule lr", "lr"),
        (X4_IDS["H1"], "Lunar TIS  L16 c1 N, 4e-3 vs 1e-3", "X4 H1"),
        (X4_IDS["H2"], "Lunar TIS  L16 c1 N, lr 4e-3", "X4 H2"),
        (X4_IDS["H3"], "Hopper TIS  L4 c1 N, lr 2e-3", "X4 H3"),
        (X4_IDS["S1"], "Lunar TIS  L16 c1 N, 4e-3 vs 2e-3", "X4 S1"),
    ]),
    ("E", "[E] Exploratory (X1 finals [PH])", [
        ("np.hopper.tis_gae.L4.c1.Z", "Hopper TIS  L4 c1 Z", "St.1"),
        ("np.lunar.tis_gae.L16.c1.Z", "Lunar TIS  L16 c1 Z", "St.1"),
        ("x1.hopper.tis_gae.L4.c1.Nplus", "Hopper TIS  L4 c1 N+", "X1"),
        ("x3a.hopper.tis_gae.L4.c1.N.lr5e-4", "Hopper TIS  L4 c1 N, lr 5e-4", "X3a"),
    ]),
]
FOREST_XLIM = {"undisc_auc": (-10, 22), "final_return": (-22, 50), "det_final_return": (-36, 62)}
FOREST_XTICKS = {"undisc_auc": [-10, 0, 10, 20], "final_return": [-20, 0, 20, 40],
                 "det_final_return": [-30, 0, 30, 60]}


def forest_xlim(cm: dict, rows, ep: str) -> tuple[float, float]:
    """FOREST_XLIM, widened when an X4 CI would not fit (the c = 1 Z cells stay off scale by design)."""
    x0, x1 = FOREST_XLIM[ep]
    for _, kind, _, cid, _ in rows:
        c = cm.get(cid) if kind == "cell" else None
        if c is None or c.get("group") != "x4":
            continue
        lo, hi = endpoint_pct(c, ep)["ci"]
        x0, x1 = min(x0, lo - 0.04 * (x1 - x0)), max(x1, hi + 0.04 * (x1 - x0))
    return x0, x1


def forest_layout() -> tuple[list[tuple[float, str, str, str | None]], float]:
    """Rows as (y, kind, text, cell_id); kind 'head' or 'cell'."""
    rows, y = [], 0.0
    for gi, (tier, head, cells) in enumerate(FOREST_ROWS):
        if gi > 0:
            y += 0.45
        rows.append((y, "head", head, None, None))
        y += 1.0
        for cid, text, fam in cells:
            rows.append((y, "cell", text, cid, fam))
            y += 1.0
    return rows, y


def fig_endpoints_forest(res: dict, out_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    cm = cell_map(res)
    rows, ybot = forest_layout()
    H = 1.25 + 0.142 * ybot
    fig = plt.figure(figsize=(W, H))
    top_in, bot_in = 0.40, 0.98
    top, bottom = 1 - top_in / H, bot_in / H
    left, right, gap = 0.355, 0.995, 0.022
    pw = (right - left - 2 * gap) / 3
    lab = fig.add_axes([0.0, bottom, left - 0.01, top - bottom])
    lab.set_xlim(0, 1)
    lab.set_ylim(ybot - 0.4, -0.6)
    lab.axis("off")
    x_fam, x_n = 0.845, 0.975
    lab.text(x_fam, -0.85, "study", ha="center", va="bottom", fontsize=7.5, color="#555555")
    lab.text(x_n, -0.85, "$n$", ha="right", va="bottom", fontsize=7.5, color="#555555")
    for y, kind, text, cid, fam in rows:
        if kind == "head":
            lab.text(0.01, y, text, ha="left", va="center", fontsize=8, fontweight="bold")
        else:
            c = cm.get(cid)
            lab.text(0.05, y, text, ha="left", va="center", fontsize=8)
            lab.text(x_fam, y, fam, ha="center", va="center", fontsize=7.5,
                     color=INTERIM_COLOR if c is not None and c.get("interim") else "#555555")
            lab.text(x_n, y, str(c["n_pairs"]) if c is not None else "–", ha="right", va="center", fontsize=7.5,
                     color=INTERIM_COLOR if c is not None and c.get("interim") else "#555555")
    titles = {"undisc_auc": "AUC", "final_return": "Final (stochastic)",
              "det_final_return": "Final (deterministic)"}
    for i, ep in enumerate(ENDPOINTS):
        ax = fig.add_axes([left + i * (pw + gap), bottom, pw, top - bottom])
        x0, x1 = forest_xlim(cm, rows, ep)
        ax.set_xlim(x0, x1)
        ax.set_ylim(ybot - 0.4, -0.6)
        ax.axvspan(-5, 5, color=BAND, lw=0, zorder=0)
        ax.axvline(0, color=REF, lw=0.7, zorder=1)
        ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        step = FOREST_XTICKS[ep][1] - FOREST_XTICKS[ep][0]
        while (x1 - x0) / step > 5.5:           # widened by an X4 CI: coarser ticks
            step = {10: 20, 20: 25, 25: 50, 30: 60, 50: 100, 60: 100}.get(step, 2 * step)
        ax.set_xticks([t for t in np.arange(math.ceil(x0 / step) * step, x1 + 1e-9, step)])
        ax.set_title(titles[ep], loc="center")
        for y, kind, text, cid, fam in rows:
            if kind == "head":
                continue
            c = cm.get(cid)
            if c is None:   # X4 cell with < 3 complete pairs (interim): not evaluable yet
                if i == 0:
                    ax.text(x0 + 0.02 * (x1 - x0), y, "not evaluable yet (INTERIM)", ha="left", va="center",
                            fontsize=6.5, color=INTERIM_COLOR)
                continue
            e = endpoint_pct(c, ep)
            col = TASK_COLOR[c["task"]]
            mk = TASK_MARKER[c["task"]]
            lo, hi = e["ci"]
            fk = fill_kind(e["label"], c["eval_set"])
            if e["mean"] > x1 or e["mean"] < x0:  # off scale: arrow at the edge with the value
                xe = x1 if e["mean"] > x1 else x0
                ax.plot([xe - (x1 - x0) * 0.015], [y], marker=">" if e["mean"] > x1 else "<", markersize=5,
                        color=col, markeredgecolor=col,
                        markerfacecolor=col if fk == "filled" else "white", linestyle="none", zorder=3,
                        clip_on=False)
                # right-aligned next to the arrow, on a white box so grid lines do not run through it
                ax.text(xe - (x1 - x0) * 0.045, y, fig_minus(f"{e['mean']:+.0f} [{lo:.0f}, {hi:.0f}]"),
                        ha="right", va="center", fontsize=7, color="#333333", zorder=4,
                        bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none"))
                continue
            if c.get("group") == "x4":
                x4_mark(ax, e["mean"], y, max(lo, x0), min(hi, x1), col, ms=7.0, cap=2.4, lw=1.2, horizontal=True,
                        z=3.0)
                continue
            ax.plot([max(lo, x0), min(hi, x1)], [y, y], color=col, lw=1.0, zorder=2, solid_capstyle="butt")
            ax.plot([e["mean"]], [y], zorder=3, **marker_kw(fk, col, mk, 4.6))
        ax.set_xlabel(f"$d$ ({PCT} of gap)", labelpad=1.5)
    h = [Line2D([], [], **marker_kw("filled", TASK_COLOR["hopper"], "o", 4.6)),
         Line2D([], [], **marker_kw("filled", TASK_COLOR["lunar"], "s", 4.6)),
         Line2D([], [], **marker_kw("filled", "#555555", "o", 4.6)),
         Line2D([], [], **marker_kw("half", "#555555", "o", 4.6)),
         Line2D([], [], marker=">", color="#555555", markerfacecolor="white", linestyle="none", markersize=5),
         Patch(facecolor=BAND, edgecolor="none"),
         Line2D([], [], **x4_kw("#555555", 9.0))]
    labs = ["Hopper", "LunarLander", "pre-registered: [C]/[P]/[D]",
            "exploratory or post hoc: [E]/[PH]", f"off scale: $d$ [95{PCT} CI] printed",
            f"equivalence band $\\pm$5{PCT} ($=\\pm\\delta$)",
            f"X4, pre-registered [P], {x4_n_text(res)} (seeds 1000-1039, confirm eval); S1 = sensitivity, "
            "outside the Holm family"]
    order = [0, 2, 1, 3, 4, 5]
    leg = fig.legend([h[i] for i in order], [labs[i] for i in order], loc="lower left",
                     bbox_to_anchor=(0.01, 0.19 / H), ncol=3, frameon=False, handletextpad=0.4, columnspacing=1.4,
                     labelspacing=0.3)
    fig.add_artist(leg)
    fig.legend([h[6]], [labs[6]], loc="lower left", bbox_to_anchor=(0.01, 0.0), frameon=False, handletextpad=0.4)
    mark_interim(fig, res)
    return save(fig, out_dir, "fig_endpoints_forest")


# ----------------------------------------------------------------------------------------------- F4

def mean_curve(run_dirs: list[Path]) -> dict:
    """Mean +- SE of the learner's stochastic undiscounted return at each evaluation index (step 0, calibration end,
    every interval eval, final eval), plotted at the median env_steps of that index.  Every run must have the same
    number of evaluations; the last point is the 'final' eval, so its mean equals the JSON final_return arm mean."""
    ys, xs, tags = [], [], None
    for d in run_dirs:
        ev = read_jsonl(Path(d) / "eval.jsonl")
        x, y = curve(ev)
        t = [e["tag"] for e in ev if "learner" in e]
        if tags is None:
            tags = t
        if t != tags:
            raise ValueError(f"{d}: evaluation tags {t} differ from {tags}")
        if t[-1] != "final":
            raise ValueError(f"{d}: last evaluation is not 'final'")
        xs.append(x)
        ys.append(y)
    X, Y = np.vstack(xs), np.vstack(ys)
    n = Y.shape[0]
    return {"n": n, "tags": tags, "x": np.median(X, axis=0).tolist(), "x_min": X.min(axis=0).tolist(),
            "x_max": X.max(axis=0).tolist(), "mean": Y.mean(axis=0).tolist(),
            "se": (Y.std(axis=0, ddof=1) / math.sqrt(n)).tolist()}


def cell_runs(cell: dict, arm: str) -> list[Path]:
    pat = str(ROOT / cell["source_glob"][arm])
    dirs = sorted(Path(p) for p in glob.glob(pat))
    ac = cell["arm_counts"][arm]
    if len(dirs) != ac["complete_valid"] or ac["failed_terminal"] or ac["audit_invalid"] or \
            ac["unfinished_or_missing"]:
        raise SystemExit(f"{cell['id']}[{arm}]: glob finds {len(dirs)} runs, JSON counts {ac['complete_valid']} "
                         f"complete/valid with failures {ac['failed_terminal']} {ac['audit_invalid']} "
                         f"{ac['unfinished_or_missing']}; refusing to plot an unaudited set")
    return dirs


CURVE_PANELS = [  # (cell, title, corner for the effect-size text)
    ("np.hopper.tis_gae.L4.c1.N", "(a) Hopper c1 N, shared lr 1e-3 (Stage 1)", "upper left"),
    (TUNED_ID, "(b) Hopper c1 N, per-arm house-rule lr (lr follow-up)", "upper left"),
    ("np.lunar.tis_gae.L16.c1.W", "(c) LunarLander c1 W, shared lr 1e-3 (Stage 1)", "upper left"),
]
# X4 panels: (key, title, task, [(arm, colour, line style, legend text)], tests whose effects are printed)
X4_CURVE_PANELS = [
    ("x4.lunar", "(d) LunarLander c1 N, X4, lr 1e-3 / 4e-3", "lunar",
     [("L-off-1e-3", C_OFF, (0, (3.5, 1.8)), "SC-off 1e-3"), ("L-off-4e-3", C_OFF, "-", "SC-off 4e-3"),
      ("L-on-4e-3", C_ON, "-", "SC-on 4e-3")], ("H1", "H2")),
    ("x4.hopper", "(e) Hopper c1 N, X4, both arms at lr 2e-3", "hopper",
     [("H-off-2e-3", C_OFF, "-", "SC-off 2e-3"), ("H-on-2e-3", C_ON, "-", "SC-on 2e-3")], ("H3",)),
]


def x4_arm_runs(res: dict, arm: str) -> list[Path]:
    """Run dirs of the complete, audit-valid runs of one X4 arm, exactly the seeds counted in control_cells.json
    (x4.arms[arm].seeds_complete_valid); each must still be 'complete'."""
    A = res["x4"]["arms"][arm]
    dirs = [ROOT / A["run_glob"].replace("*", str(s)) for s in A["seeds_complete_valid"]]
    for d in dirs:
        st = json.loads((d / "status.json").read_text())["state"]
        if st != "complete":
            raise SystemExit(f"{d}: state {st}, but control_cells.json counts it as complete")
    if len(dirs) != A["complete_valid"]:
        raise SystemExit(f"X4 {arm}: {len(dirs)} dirs != complete_valid {A['complete_valid']}")
    return dirs


def curve_data(res: dict) -> dict:
    cm = cell_map(res)
    out = {}
    for cid, _, _ in CURVE_PANELS:
        c = cm[cid]
        task = c["task"]
        K = res["constants"][task]
        J, G = K["J_random"], K["G_task"]
        arms = {}
        for arm in ("off", "on"):
            mc = mean_curve(cell_runs(c, arm))
            mc["norm_mean"] = [100 * (v - J) / G for v in mc["mean"]]
            mc["norm_se"] = [100 * v / G for v in mc["se"]]
            # consistency with the JSON (the final eval IS the final_return endpoint)
            fin = c["endpoints"]["final_return"]["arms"][arm]
            if abs(mc["mean"][-1] - fin["mean"]) > 1e-6 * max(1.0, abs(fin["mean"])) or mc["n"] != fin["n"]:
                raise SystemExit(f"{cid}[{arm}]: curve final mean {mc['mean'][-1]} (n={mc['n']}) != JSON "
                                 f"final_return {fin['mean']} (n={fin['n']})")
            arms[arm] = mc
        out[cid] = {"task": task, "lr": c["lr"], "n_pairs": c["n_pairs"], "eval_set": c["eval_set"],
                    "label": c["label"], "J_random": J, "G_task": G, "arms": arms}
    for key, _, task, series, tests in X4_CURVE_PANELS:
        K = res["constants"][task]
        J, G = K["J_random"], K["G_task"]
        arms = {}
        for arm, *_ in series:
            A = res["x4"]["arms"][arm]
            if A["complete_valid"] < 2:
                continue
            mc = mean_curve(x4_arm_runs(res, arm))
            mc["norm_mean"] = [100 * (v - J) / G for v in mc["mean"]]
            mc["norm_se"] = [100 * v / G for v in mc["se"]]
            fin = A["endpoints"]["final_return"]
            if abs(mc["mean"][-1] - fin["mean"]) > 1e-6 * max(1.0, abs(fin["mean"])) or mc["n"] != fin["n"]:
                raise SystemExit(f"X4 {arm}: curve final mean {mc['mean'][-1]} (n={mc['n']}) != JSON "
                                 f"x4.arms final_return {fin['mean']} (n={fin['n']})")
            mc["seeds"] = A["seeds_complete_valid"]
            arms[arm] = mc
        out[key] = {"task": task, "x4": True, "eval_set": "confirm", "label": "P", "J_random": J, "G_task": G,
                    "interim": x4_interim(res), "tests": list(tests), "arms": arms,
                    "note": "every complete, audit-valid run of each arm (x4.arms[arm].seeds_complete_valid)"}
    return out


def fmt_lr(v: float) -> str:
    e = math.floor(math.log10(v) + 1e-9)
    return f"{round(v / 10 ** e, 6):g}e{e}"


def fmt_ci(e: dict) -> str:
    lo, hi = e["ci"]
    return f"{e['mean']:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def fig_minus(s: str) -> str:
    """Number text drawn inside a figure: true minus signs ('$-$' under pgf/LaTeX, U+2212 otherwise).
    Markdown output (captions.md) keeps the ASCII '-' of fmt_ci."""
    return s.replace("-", "$-$" if USE_PGF else "−")


def fmt_ci_fig(e: dict) -> str:
    return fig_minus(fmt_ci(e))


def _curve_axes(ax, N, k, nrows, ncols):
    xd = N * 1.12
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.axhline(0, color=REF, lw=0.6, zorder=1)
    ax.axhline(100, color=REF, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.axvline(N * 1.05, color=REF, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    ax.set_xlim(0, N * 1.19)
    ticks = [0, 0.5, 1.0, 1.5, 2.0] if N > 1.5 else [0, 0.25, 0.5, 0.75, 1.0]
    ax.set_xticks(ticks + [xd])
    ax.set_xticklabels([f"{t:g}" for t in ticks] + ["det."])
    if k % ncols == 0:
        ax.set_ylabel(f"return ({PCT} of PPO$-$random gap)")
    ax.set_xlabel("environment steps (millions)", labelpad=2)
    return xd


def _draw_series(ax, a, color, ls, N, xa, dm, ds, det_kind, hollow=False):
    x = np.asarray(a["x"]) / 1e6
    m, s = np.asarray(a["norm_mean"]), np.asarray(a["norm_se"])
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.2, lw=0, zorder=2)
    ax.plot(x, m, color=color, lw=1.2, ls=ls, zorder=3)
    ax.plot(x[-1:], m[-1:], marker="o", markersize=3.6, color=color, zorder=4, linestyle="none")
    if det_kind == "x4":
        x4_mark(ax, xa, dm, dm - ds, dm + ds, color, ms=7.0, cap=2.4, lw=1.0, hollow=hollow)
    else:
        ax.errorbar([xa], [dm], yerr=[ds], ecolor=color, elinewidth=1.0, zorder=4,
                    **marker_kw(det_kind, color, "D", 4.2))
    return list(m - s) + list(m + s) + [dm - ds, dm + ds]


def _legend_hits_data(ax, leg, D, box=(0.5, 0.0, 0.89, 0.36)) -> bool:
    """True if a plotted mean-curve point (or the segment between two) falls in the lower-right box (axes fraction
    x0, y0, x1, y1) that the in-panel legend occupies.  Works without a renderer (pgf backend)."""
    to_ax = ax.transData + ax.transAxes.inverted()
    for a in D["arms"].values():
        x = np.asarray(a["x"]) / 1e6
        xs = np.linspace(x.min(), x.max(), 400)
        ys = np.interp(xs, x, a["norm_mean"])
        p = to_ax.transform(np.column_stack([xs, ys]))
        if np.any((p[:, 0] > box[0]) & (p[:, 0] < box[2]) & (p[:, 1] > box[1]) & (p[:, 1] < box[3])):
            return True
    return False


def fig_speed_vs_final_curves(res: dict, out_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    cm = cell_map(res)
    data = curve_data(res)
    (out_dir / "fig_speed_vs_final_curves_data.json").write_text(json.dumps({
        "description": "Mean +- SE learning curves (learner, stochastic undiscounted return; normalised = "
                       "100 (value - J_random) / G_task) per eval index, x = median env_steps; written by "
                       "scripts/consolidate/control_figures.py from the runs' raw eval.jsonl. Panels a-c: Stage 1 / "
                       "lr follow-up cells (keys = cell ids, arms off/on). Panels d-e: X4 arms (keys x4.lunar, "
                       "x4.hopper; arms = X4 arm names), every complete audit-valid run of each arm.",
        "x4_interim": x4_interim(res), "panels": data}, indent=1))
    nrows, ncols = 3, 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(W, 7.0))
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.06, top=0.955, wspace=0.16, hspace=0.45)
    arm_col = {"off": C_OFF, "on": C_ON}
    k = 0
    for k, (cid, title, corner) in enumerate(CURVE_PANELS):
        ax = axes.flat[k]
        c, D = cm[cid], data[cid]
        N = max(D["arms"]["off"]["x"][-1], D["arms"]["on"]["x"][-1]) / 1e6
        xd = _curve_axes(ax, N, k, nrows, ncols)
        ys = []
        for arm in ("off", "on"):
            dm, ds = arm_norm(c, "det_final_return", arm)
            xa = xd + (-0.012 if arm == "off" else 0.012) * N
            lab = c["endpoints"]["det_final_return"]["arm_label"]
            ys += _draw_series(ax, D["arms"][arm], arm_col[arm], "-", N, xa, dm, ds,
                               fill_kind(lab, c["eval_set"]))
        lo, hi = min(ys + [0.0]), max(ys + [100.0])
        pad = 0.06 * (hi - lo)
        ylo, yhi = lo - pad, hi + (3.5 if corner == "upper left" else 1.0) * pad
        ax.set_ylim(ylo, yhi)
        ax.set_title(title, fontsize=8.2)
        lr = c["lr"]
        arm_lr = (f"lr off {fmt_lr(lr['off'])}, on {fmt_lr(lr['on'])}; " if lr["off"] != lr["on"] else "")
        lab_auc = c["endpoints"]["undisc_auc"]["label"]
        lab_fin = c["endpoints"]["final_return"]["label"]
        lab_det = c["endpoints"]["det_final_return"]["label"]
        txt = (f"{arm_lr}$n$ = {c['n_pairs']} pairs, {c['eval_set']} eval\n"
               f"$d$ ({PCT}):  AUC {fmt_ci_fig(endpoint_pct(c, 'undisc_auc'))} [{lab_auc}]\n"
               f"final {fmt_ci_fig(endpoint_pct(c, 'final_return'))} [{lab_fin}]\n"
               f"det. {fmt_ci_fig(endpoint_pct(c, 'det_final_return'))} [{lab_det}]")
        if corner == "upper left":
            tx, ty, ha, va = 0.015 * N, yhi - 0.03 * (yhi - ylo), "left", "top"
        else:
            tx, ty, ha, va = 0.985 * N, ylo + 0.04 * (yhi - ylo), "right", "bottom"
        ax.text(tx, ty, txt, ha=ha, va=va, fontsize=7.0, color="#333333", linespacing=1.25, zorder=5,
                bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
    x4c = x4_cells_by_test(res)
    for j, (key, title, task, series, tests) in enumerate(X4_CURVE_PANELS):
        k = len(CURVE_PANELS) + j
        ax = axes.flat[k]
        D = data[key]
        N = (2.0 if task == "hopper" else 1.0) * 1.0
        if D["arms"]:
            N = max(a["x"][-1] for a in D["arms"].values()) / 1e6
        xd = _curve_axes(ax, N, k, nrows, ncols)
        ax.set_title(title + (" — INTERIM" if D["interim"] else ""), fontsize=8.2,
                     color=INTERIM_COLOR if D["interim"] else "black")
        ys = []
        nser = len(series)
        for i, (arm, col, ls, _) in enumerate(series):
            if arm not in D["arms"]:
                continue
            A = res["x4"]["arms"][arm]["endpoints"]["det_final_return"]
            # three stars (d): centred a little right of 'det.' and 0.028 N apart, so the lr label under the
            # leftmost star clears the dotted separator at 1.05 N
            xa = (xd + (i - (nser - 1) / 2) * 0.03 * N if nser < 3
                  else xd + 0.01 * N + (i - (nser - 1) / 2) * 0.028 * N)
            hollow = ls != "-"          # SC-off at 1e-3 in (d): hollow star, like its dashed curve
            ys += _draw_series(ax, D["arms"][arm], col, ls, N, xa, A["norm_score"], A["norm_score_se"], "x4",
                               hollow=hollow)
            # same-colour stars (two SC-off arms in (d)) are told apart by the lr written under each
            if sum(1 for _, c2, *_r in series if c2 == col) > 1:
                ax.annotate(fmt_lr(res["x4"]["arms"][arm]["actor_lr"]), (xa, A["norm_score"] - A["norm_score_se"]),
                            xytext=(0, -3.5), textcoords="offset points", ha="center", va="top", fontsize=7.0,
                            color="#444444", zorder=5)
        lo, hi = min(ys + [0.0]), max(ys + [100.0])
        pad = 0.06 * (hi - lo)
        ylo, yhi = lo - pad, hi + pad
        ax.set_ylim(ylo, yhi)
        ns = [res["x4"]["arms"][arm]["complete_valid"] for arm, *_ in series]
        ntxt = (f"X4, $n$ = {ns[0]} per arm" if len(set(ns)) == 1 else
                "X4, $n$ = " + " / ".join(str(n) for n in ns))
        hh = [Line2D([], [], color=col, ls=ls, lw=1.2) for _, col, ls, _ in series]
        leg = ax.legend(hh, [lab for *_, lab in series], loc="lower right", fontsize=7.0, title=ntxt,
                        title_fontsize=7.0, frameon=True, framealpha=0.9, edgecolor="none", handlelength=2.2,
                        borderpad=0.3, labelspacing=0.25, bbox_to_anchor=(0.875, 0.01))
        if D["arms"] and _legend_hits_data(ax, leg, D):
            leg.remove()
            leg = ax.legend(hh, [lab for *_, lab in series], loc="upper left", fontsize=7.0, title=ntxt,
                            title_fontsize=7.0, frameon=True, framealpha=0.9, edgecolor="none", handlelength=2.2,
                            borderpad=0.3, labelspacing=0.25)
        leg.get_frame().set_facecolor("white")
        if not D["arms"]:
            ax.text(0.5 * N, 0.6 * (ylo + yhi), "no complete X4 run of these arms yet", ha="center", va="center",
                    fontsize=7, color=INTERIM_COLOR)
    # free sixth panel: legend and the X4 effect sizes of panels d-e
    lax = axes.flat[nrows * ncols - 1]
    lax.axis("off")
    h = [Line2D([], [], color=C_OFF, lw=1.2), Line2D([], [], color=C_ON, lw=1.2),
         Line2D([], [], color=C_OFF, lw=1.2, ls=(0, (3.5, 1.8))),
         Patch(facecolor="#888888", alpha=0.3, edgecolor="none"),
         Line2D([], [], marker="o", markersize=3.6, color="#555555", linestyle="none"),
         Line2D([], [], **marker_kw("filled", "#555555", "D", 4.2)),
         Line2D([], [], **x4_kw("#555555", 8.5)),
         Line2D([], [], **x4_kw(C_OFF, 8.5, hollow=True))]
    labs = ["SC-off", "SC-on", "SC-off at 1e-3 (d)", "mean $\\pm$ SE over seeds", "final eval (stochastic)",
            "det. final $\\pm$ SE (a-c)", "det. final, X4 (d, e)", "det. X4, SC-off 1e-3"]
    lax.legend(h, labs, loc="upper left", frameon=False, handletextpad=0.5, labelspacing=0.35, ncol=2,
               columnspacing=1.0, bbox_to_anchor=(-0.02, 1.06))
    lines = [f"X4 effects $d$ ({PCT} of gap) [95{PCT} CI], all [P]:"]
    for t, desc in (("H1", "Lunar on 4e-3 $-$ off 1e-3"), ("H2", "Lunar on 4e-3 $-$ off 4e-3"),
                    ("H3", "Hopper on 2e-3 $-$ off 2e-3")):
        c = x4c.get(t)
        if c is None:
            lines.append(f"{t}, {desc}: not evaluable yet")
            continue
        hp = c.get("holm", {}).get("p_holm")
        lines.append(f"{t}, {desc}, $n$ = {c['n_pairs']}" + (f" (Holm $p$ {hp:.1g})" if hp is not None else ""))
        lines.append(f"   AUC {fmt_ci_fig(endpoint_pct(c, 'undisc_auc'))};  "
                     f"final {fmt_ci_fig(endpoint_pct(c, 'final_return'))}")
        lines.append(f"   det. {fmt_ci_fig(endpoint_pct(c, 'det_final_return'))}")
    if x4_interim(res):
        lines[0] += "  INTERIM"
    lax.text(0.0, 0.6, "\n".join(lines), transform=lax.transAxes, ha="left", va="top", fontsize=7.0,
             color="#333333", linespacing=1.3)
    mark_interim(fig, res)
    return save(fig, out_dir, "fig_speed_vs_final_curves")


# ----------------------------------------------------------------------------------------------- captions

CAPTION_BEGIN = "<!-- X4-STATUS:BEGIN (generated by scripts/consolidate/control_figures.py; do not edit by hand) -->"
CAPTION_END = "<!-- X4-STATUS:END -->"


def x4_caption_block(res: dict) -> str:
    """The X4 part of captions.md that depends on the data: run status, n, interim flag, readings."""
    X = res["x4"]
    rs = X["run_status"]
    o = [CAPTION_BEGIN, "",
         "### X4 data status (generated)", ""]
    if X["interim"]:
        o += [f"**INTERIM.** {rs['complete']} of {rs['planned']} X4 runs are complete, {rs['failed_terminal']} failed "
              f"and {rs['pending']} are not terminal. Every X4 mark in Figures 1-4 is an interim look (descriptive "
              "only, X4_DESIGN.md 'Interim looks'), and each figure carries an orange 'INTERIM' mark. Regenerate "
              "after all X4 runs finish (`control_evidence.py --require-x4-complete`, then this script).", ""]
    else:
        o += [f"All {rs['planned']} X4 runs are terminal ({rs['complete']} complete, {rs['failed_terminal']} failed).",
              ""]
    o += ["| X4 arm | task | method | lr | complete / planned | failed | not terminal |", "|---|---|---|---|---|---|---|"]
    for arm, A in X["arms"].items():
        o.append(f"| {arm} | {A['task']} | {A['method']} | {fmt_lr(A['actor_lr'])} | {A['complete_valid']}/{A['planned']} "
                 f"| {len(A['failed_terminal'])} | {len(A['pending'])} |")
    o += ["", "| X4 test | contrast | pairs | AUC d (% of gap) [95% CI] | final | det. final | Holm p (X4, size 3) | "
          "reading |", "|---|---|---|---|---|---|---|---|"]
    cm = x4_cells_by_test(res)
    for t, e in X["tests"].items():
        c = cm.get(t)
        if c is None:
            o.append(f"| {t} | {e['description']} | < 3 | not evaluable | | | "
                     f"{'%.2g' % e['p_holm'] if e.get('p_holm') is not None else '–'} | not evaluable |")
            continue
        ph = f"{e['p_holm']:.2g}" if "p_holm" in e else f"outside the family (unadjusted p {e['p_unadjusted']:.2g})"
        o.append(f"| {t} | {e['description']} | {c['n_pairs']} | {fmt_ci(endpoint_pct(c, 'undisc_auc'))} | "
                 f"{fmt_ci(endpoint_pct(c, 'final_return'))} | {fmt_ci(endpoint_pct(c, 'det_final_return'))} | {ph} | "
                 f"{', '.join(e['reading'])} |")
    u = X["usable_range"]
    o += ["", "Usable step-size range conditions ([D] contrasts; verdict threshold [PH]; condition 3 [P]; descriptive, "
          "about these rates only, not a test; caveats in CONTROL_CONSOLIDATED.md §1.3 and control_tables.md): "
          + "; ".join(f"{TASK_NAME[k]} {v['status']}" for k, v in u.items()) + ".", "", CAPTION_END]
    return "\n".join(o)


def update_captions(res: dict, out_dir: Path) -> Path | None:
    p = out_dir / "captions.md"
    if not p.exists():
        return None
    txt = p.read_text()
    if CAPTION_BEGIN not in txt or CAPTION_END not in txt:
        print(f"WARNING: {p} has no X4-STATUS markers; X4 status block not written")
        return None
    i0, i1 = txt.index(CAPTION_BEGIN), txt.index(CAPTION_END) + len(CAPTION_END)
    p.write_text(txt[:i0] + x4_caption_block(res) + txt[i1:])
    return p


# ----------------------------------------------------------------------------------------------- main

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells", default=str(CELLS_JSON))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--plain", action="store_true", help="skip pgf/pdflatex even if available")
    ap.add_argument("--only", nargs="*", default=None, help="subset: lr_one_scale lr_arms forest curves")
    a = ap.parse_args(argv)
    setup_style(force_plain=a.plain)
    res = load_cells(Path(a.cells))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = {"lr_one_scale": fig_lr_one_scale, "lr_arms": fig_lr_arms, "forest": fig_endpoints_forest,
            "curves": fig_speed_vs_final_curves}
    for name, fn in jobs.items():
        if a.only and name not in a.only:
            continue
        for p in fn(res, out):
            print(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p)
    cp = update_captions(res, out)
    if cp:
        print(f"{cp.relative_to(ROOT) if cp.is_relative_to(ROOT) else cp} (X4 status block)")
    if x4_interim(res):
        rs = res["x4"]["run_status"]
        print(f"*** X4 INTERIM: figures carry an INTERIM mark ({rs['complete']}/{rs['planned']} runs complete) ***")
    print(f"backend: {'pgf + pdflatex (XCharter)' if USE_PGF else 'Agg (serif fallback)'}")


if __name__ == "__main__":
    main()
