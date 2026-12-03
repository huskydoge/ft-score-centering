#!/usr/bin/env python
"""[E/PH] Hopper L4 c1 N lr sweep (lr pilot + X2; seeds 0-9, tuning eval): per-lr paired d with a 95 % t CI, and the
paired SC-off comparison 5e-4 vs 1e-3 on the same pilot seeds.

The per-arm means are the pre-specified descriptive output (LR_DESIGN.md, X2_DESIGN.md); the paired d per lr and the
5e-4 vs 1e-3 SC-off paired contrast were added after review (post hoc).

Usage: .venv/bin/python scripts/next_phase/hopper_lr_paired.py --out results/next_phase_x2/hopper_lr_paired.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats as sst

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
ROOTS = {"2.5e-4": ROOT / "results/next_phase_x2/runs", "5e-4": ROOT / "results/next_phase_lr/runs",
         "1e-3": ROOT / "results/next_phase_lr/runs", "2e-3": ROOT / "results/next_phase_lr/runs",
         "4e-3": ROOT / "results/next_phase_lr/runs"}
PAT = "fu.pilot_stress.hopper.{m}.L4.c1.N.K16.lr{lr}.s{s}"


def tci(d) -> dict:
    d = np.asarray(d, float)
    m, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))
    h = float(sst.t.ppf(0.975, len(d) - 1) * se)
    return {"n": int(len(d)), "mean": m, "t_ci": [m - h, m + h], "n_pos": int((d > 0).sum())}


def main() -> None:
    from sc_rl.followup.analysis import load, summarize

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    auc = {}
    for lr, root in ROOTS.items():
        for m in ("tis_gae", "tis_gae_sc"):
            for s in range(10):
                rd = root / PAT.format(m=m, lr=lr, s=s)
                if json.load(open(rd / "status.json"))["state"] == "complete":
                    auc[(lr, m, s)] = float(summarize(load(rd))["undisc_auc"])
    out = {"status": "per-arm means pre-specified (descriptive); paired d and the off 5e-4 vs 1e-3 contrast post hoc",
           "per_lr": {}}
    for lr in ROOTS:
        seeds = [s for s in range(10) if (lr, "tis_gae", s) in auc and (lr, "tis_gae_sc", s) in auc]
        out["per_lr"][lr] = {"off_mean": float(np.mean([auc[(lr, "tis_gae", s)] for s in seeds])),
                             "on_mean": float(np.mean([auc[(lr, "tis_gae_sc", s)] for s in seeds])),
                             "d": tci([auc[(lr, "tis_gae_sc", s)] - auc[(lr, "tis_gae", s)] for s in seeds])}
    seeds = [s for s in range(10) if ("5e-4", "tis_gae", s) in auc and ("1e-3", "tis_gae", s) in auc]
    out["off_5e-4_minus_off_1e-3_paired"] = tci([auc[("5e-4", "tis_gae", s)] - auc[("1e-3", "tis_gae", s)] for s in seeds])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for lr, r in out["per_lr"].items():
        d = r["d"]
        print(f"{lr:7s} off {r['off_mean']:6.1f} on {r['on_mean']:6.1f} d {d['mean']:+7.1f} [{d['t_ci'][0]:+.1f}, "
              f"{d['t_ci'][1]:+.1f}] {d['n_pos']}/{d['n']} positive")
    o = out["off_5e-4_minus_off_1e-3_paired"]
    print(f"off 5e-4 - off 1e-3 (paired, pilot seeds): {o['mean']:+.1f} [{o['t_ci'][0]:+.1f}, {o['t_ci'][1]:+.1f}] "
          f"{o['n_pos']}/{o['n']} positive")


if __name__ == "__main__":
    main()
