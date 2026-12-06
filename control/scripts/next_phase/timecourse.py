#!/usr/bin/env python
"""[PH] Time course of SC's effect: paired d(t) = return(SC-on) - return(SC-off) at fixed fractions of N.

Post hoc (added 2026-11-07, after the Stage 1 interim and the diag_010 direction results). Descriptive only.
Each run's learner eval curve (undiscounted return, stochastic policy) is linearly interpolated at t = 0, 0.1, ..., 1.0
of nominal_steps; d(t) is averaged over the seeds where both arms are complete. Reported with the SE over seeds.

Usage: .venv/bin/python scripts/next_phase/timecourse.py --out results/next_phase/stage2/timecourse.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
GRID = np.linspace(0.0, 1.0, 11)
CELLS = {
    "hopper.L4.c1.N (Stage 1, lr 1e-3)": ("results/next_phase/runs/fu.np_B.hopper.{m}.L4.c1.N.K16.s{s}", range(300, 500)),
    "hopper.L4.c1.W (Stage 1)": ("results/next_phase/runs/fu.np_B.hopper.{m}.L4.c1.D1.K16.s{s}", range(300, 500)),
    "hopper.L4.c2.N K1024 (Stage 1)": ("results/next_phase/runs/fu.np_B.hopper.{m}.L4.c2.N.K1024.s{s}", range(300, 500)),
    "hopper.L4.c1.N+ (X1)": ("results/next_phase_x/runs/fu.np_x1.hopper.{m}.L4.c1.Nplus.K16.s{s}", range(700, 800)),
    "hopper.L4.c1.N lr 5e-4 (X3a)": ("results/next_phase_x3/runs/fu.np_x3.hopper.{m}.L4.c1.N.K16.lr5e-4.s{s}",
                                     range(800, 1000)),
    "lunar.L16.c1.N (Stage 1)": ("results/next_phase/runs/fu.np_A.lunar.{m}.L16.c1.N.s{s}", range(0, 1000)),
    "lunar.L16.c1.W (Stage 1)": ("results/next_phase/runs/fu.np_A.lunar.{m}.L16.c1.D1.s{s}", range(0, 1000)),
}


def complete(p: Path) -> bool:
    try:
        return json.load(open(p / "status.json"))["state"] == "complete"
    except Exception:  # noqa: BLE001
        return False


def main() -> None:
    from sc_rl.followup.analysis import curve, load

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"status": "post hoc, descriptive", "grid_fraction_of_N": GRID.tolist(), "cells": {}}
    for name, (pat, seeds) in CELLS.items():
        rows = []
        for s in seeds:
            pa, pb = ROOT / pat.format(m="tis_gae", s=s), ROOT / pat.format(m="tis_gae_sc", s=s)
            if not (complete(pa) and complete(pb)):
                continue
            ra, rb = load(pa), load(pb)
            N = float(ra["manifest"]["config"]["nominal_steps"])
            xa, ya = curve(ra["evals"])
            xb, yb = curve(rb["evals"])
            if len(xa) < 2 or len(xb) < 2 or xa[-1] < N or xb[-1] < N:
                continue
            rows.append(np.interp(GRID * N, xb, yb) - np.interp(GRID * N, xa, ya))
        if not rows:
            continue
        D = np.array(rows)
        m, se = D.mean(0), D.std(0, ddof=1) / math.sqrt(len(D))
        out["cells"][name] = {"n": len(D), "d": m.tolist(), "se": se.tolist()}
        print(f"{name}  n={len(D)}")
        print("   t/N: " + " ".join(f"{f:6.1f}" for f in GRID))
        print("   d  : " + " ".join(f"{v:+6.0f}" for v in m))
        print("   se : " + " ".join(f"{v:6.0f}" for v in se))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
