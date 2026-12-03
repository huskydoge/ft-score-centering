#!/usr/bin/env python
"""Dose-response variants across the 13 Stage 1 cells: the pre-registered statistic on subsets, and post hoc
predictors.

* Pre-registered (DESIGN.md, descriptive): x = signed sqrt of the pooled drift S on the SC-off arm at diag_050/diag_090,
  y = mean d / delta_task; Spearman rho(x, y) and rho(x, |y|) over all cells. Taken from stage1.json as is.
* [PH] the same statistic restricted to the 11 confirmatory cells.
* [PH] x10: the same drift statistic at the 10 % checkpoint (results/next_phase/stage2/drift_diag010.json).
* [PH] relative KL reduction: -(KL_on - KL_off) / KL_off, whole-run, paired (mechanism.py outputs).
* [PH] noise-variance reduction: 1 - noise_var_ratio(SC/off) on the SC-off arm at diag_050/090 (drift_cells.json).

Usage: .venv/bin/python scripts/next_phase/dose_response_ph.py --out results/next_phase/stage2/dose_response_ph.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats as sst

ROOT = Path(__file__).resolve().parents[2]
MECH = ROOT / "results/next_phase/stage2/mechanism"


def sp(x, y) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    r, p = sst.spearmanr(x[ok], y[ok])
    return {"n": int(ok.sum()), "rho": float(r), "p": float(p)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default=str(ROOT / "results/next_phase/analysis/stage1.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    A = json.load(open(a.analysis))
    dr = A["dose_response"]["cells"]
    D50 = json.load(open(ROOT / "results/next_phase/diagnostics/drift_cells.json"))["cells"]
    D10 = json.load(open(ROOT / "results/next_phase/stage2/drift_diag010.json"))["cells"]
    mech = {}
    for f in ("np_A.json", "np_BC_hopper.json", "np_V.json"):
        mech.update(json.load(open(MECH / f))["cells"])
    rows = []
    for c, v in sorted(dr.items()):
        m = mech[c]
        kl_off = m["arms"]["off"]["whole"]["kl_q_p_mean"]["mean"]
        dkl = m["paired_whole"]["kl_q_p_mean"]["mean"]
        rows.append({"cell": c, "label": v["label"], "x": v["x"], "y": v["y"],
                     "x10": D10[c]["off"]["x_signed_sqrt_S"],
                     "rel_kl_reduction": -dkl / kl_off if kl_off else float("nan"),
                     "noise_var_reduction": 1.0 - D50[c]["off"]["noise_var_ratio_sc_over_base"]})
    out = {"status": "x/y over all cells = pre-registered (descriptive), copied from the analysis; everything else post hoc",
           "analysis": a.analysis, "cells": rows, "spearman": {}}
    for subset, R in (("all", rows), ("confirmatory", [r for r in rows if r["label"] == "confirmatory"])):
        y = [r["y"] for r in R]
        S = out["spearman"][subset] = {}
        for k in ("x", "x10", "rel_kl_reduction", "noise_var_reduction"):
            S[f"{k}_vs_y"] = sp([r[k] for r in R], y)
            S[f"{k}_vs_abs_y"] = sp([r[k] for r in R], np.abs(y))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for r in rows:
        print(f"{r['cell']:28s} {r['label'][:5]} x={r['x']:+.3f} x10={r['x10']:+.3f} relKL={r['rel_kl_reduction']:+.2f} "
              f"noise={r['noise_var_reduction']:+.2f} y={r['y']:+.2f}")
    for subset, S in out["spearman"].items():
        print(subset, {k: f"{v['rho']:+.2f} (p {v['p']:.3f}, n {v['n']})" for k, v in S.items()})


if __name__ == "__main__":
    main()
