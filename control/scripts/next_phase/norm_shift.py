#!/usr/bin/env python
"""[PH] Size of the batch-normalisation shift |mu_B| / sigma_B of the raw advantage, at the D checkpoints.

The direction diagnostic D (Stage 2) saved, per checkpoint, behaviour batches (bsc__*) with the raw-advantage mean and
SD of each batch. For each cell and checkpoint set this reports the median over checkpoints of the per-checkpoint
median |mu_B| / sigma_B. Post hoc (added 2026-11-07 after an adversarial review found the doc's figure had no saved
source). Light: reads only the saved .npz files under results/next_phase/stage2/direction/out*/.

Usage: .venv/bin/python scripts/next_phase/norm_shift.py --out results/next_phase/stage2/norm_shift.json
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RE = re.compile(r"^fu\.np_[A-Z]\.(?P<task>[a-z]+)\.(?P<algo>[a-z_]+?)(?P<sc>_sc)?\.(?P<rest>.+)\.s(?P<seed>\d+)$")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    per = defaultdict(list)
    for f in sorted(glob.glob(str(ROOT / "results/next_phase/stage2/direction/out*/*/diag_*.npz"))):
        p = Path(f)
        m = RE.match(p.parent.name)
        if not m:
            continue
        z = np.load(f)
        if "bsc__adv_raw_mean" not in z.files:
            continue
        mu, sd = z["bsc__adv_raw_mean"], z["bsc__adv_raw_std"]
        ok = np.isfinite(mu) & np.isfinite(sd) & (sd > 0)
        if not ok.any():
            continue
        ck = "diag_010" if p.stem == "diag_010" else "diag_050_090"
        cell = f"{m['task']}.{m['algo']}.{m['rest']}|{'on' if m['sc'] else 'off'}"
        per[(cell, ck)].append(float(np.median(np.abs(mu[ok]) / sd[ok])))
    out = {"status": "post hoc, descriptive", "statistic": "median over checkpoints of median_B |mu_B|/sigma_B (bsc batches)",
           "cells": {}}
    for (cell, ck), v in sorted(per.items()):
        out["cells"].setdefault(cell, {})[ck] = {"n_checkpoints": len(v), "median": float(np.median(v)),
                                                 "min": float(np.min(v)), "max": float(np.max(v))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for cell, d in out["cells"].items():
        print(f"{cell:40s} " + "  ".join(f"{k}: {v['median']:.3f} (n {v['n_checkpoints']})" for k, v in d.items()))


if __name__ == "__main__":
    main()
