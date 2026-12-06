#!/usr/bin/env python
"""Within-cell, per-seed association between SC's effect and SC-off run metrics.

* Pre-specified (configs/next_phase/STAGE2_PLAN.md, "Mechanism checks"; exploratory): the Spearman correlation across
  seeds between per-seed d = AUC(on) - AUC(off) and the SC-off run's whole-run mean rel_center_grad_unbiased.
* Post hoc (added 2026-11-07 after the diag_010 direction results; labelled as such): Spearman of d against the SC-off
  run's mean kl_q_p_mean and tail_mass over the first 40 % of training (bins 0-3 of 10), and over the whole run.
  Caveat: an SC-off run that diverges has both a high KL and a low AUC, so a positive association is partly mechanical.
  This is a consistency check, not a causal test.

Pre-specified: spearman_d_vs_rel_center_grad_unbiased.whole only. Everything else (".early" variants, KL, tail
mass, AUC(off) vs KL) is post hoc.

Usage: .venv/bin/python scripts/next_phase/within_cell.py --out results/next_phase/stage2/within_cell.json
       [--glob 'results/next_phase/runs/fu.np_*' --glob 'results/next_phase_x/runs/fu.np_x1.*' ...]
       (each --glob adds a set of run dirs; with no --glob the default is results/next_phase/runs/fu.np_*)
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats as sst

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
NB = 10
EARLY = 4                                   # bins 0..3 = first 40 % of N
METRICS = ("rel_center_grad_unbiased", "kl_q_p_mean", "tail_mass")
RE = re.compile(r"^fu\.(?P<block>[^.]+)\.(?P<task>[a-z]+)\.(?P<method>[a-z_]+)\.(?P<rest>.+)\.s(?P<seed>\d+)$")


def off_metrics(rd: str) -> dict | None:
    p = Path(rd)
    try:
        if json.load(open(p / "status.json"))["state"] != "complete":
            return None
        N = json.load(open(p / "manifest.json"))["config"]["nominal_steps"]
    except Exception:  # noqa: BLE001
        return None
    whole, early, nonfinite = defaultdict(list), defaultdict(list), defaultdict(int)
    with open(p / "metrics.jsonl") as f:
        for line in f:
            r = json.loads(line)
            b = min(NB - 1, int(NB * r["env_steps"] / N))
            for k in METRICS:
                v = r.get(k)
                if isinstance(v, str) and v in ("inf", "-inf", "nan"):       # JsonlWriter's non-finite encoding
                    nonfinite[k] += 1
                    continue
                if isinstance(v, (int, float)) and math.isfinite(v):
                    whole[k].append(v)
                    if b < EARLY:
                        early[k].append(v)
    out = {"run": p.name, "nonfinite_dropped": sum(nonfinite.values())}
    for k in METRICS:
        out[f"{k}.whole"] = float(np.mean(whole[k])) if whole[k] else float("nan")
        out[f"{k}.early"] = float(np.mean(early[k])) if early[k] else float("nan")
    return out


def cell_key(run_id: str) -> tuple[str, int] | None:
    m = RE.match(run_id)
    if not m:
        return None
    meth = m["method"].replace("_sc", "")
    return f"{m['block']}.{m['task']}.{meth}.{m['rest']}", int(m["seed"])


def auc(rd: str) -> float:
    from sc_rl.followup.analysis import load, summarize

    return float(summarize(load(Path(rd)))["undisc_auc"])


def spearman(x, y) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return {"n": int(ok.sum())}
    r, p = sst.spearmanr(x[ok], y[ok])
    return {"n": int(ok.sum()), "rho": float(r), "p": float(p)}


def partial_spearman(x, y, z) -> dict:
    """Spearman partial correlation of x and y given z: Pearson correlation of the rank residuals after a linear fit
    on rank(z)."""
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if ok.sum() < 6:
        return {"n": int(ok.sum())}
    rx, ry, rz = (sst.rankdata(v[ok]) for v in (x, y, z))
    Z = np.column_stack([np.ones_like(rz), rz])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    r = float(np.corrcoef(ex, ey)[0, 1])
    n = int(ok.sum())
    t = r * math.sqrt((n - 3) / max(1e-12, 1 - r * r))
    return {"n": n, "rho": r, "p": float(2 * sst.t.sf(abs(t), n - 3))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", action="append", default=None,
                    help="run-dir globs (default: results/next_phase/runs/fu.np_*); SC-off arms are tis_gae / vtrace")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    globs = a.glob or [str(ROOT / "results/next_phase/runs/fu.np_*")]
    dirs = sorted(d for g in globs for d in glob.glob(g))
    pairs = defaultdict(dict)
    for d in dirs:
        k = cell_key(Path(d).name)
        if k is None:
            continue
        arm = "on" if Path(d).name.split(".")[3].endswith("_sc") else "off"
        pairs[k][arm] = d
    keys = [k for k, v in pairs.items() if "on" in v and "off" in v]
    with ProcessPoolExecutor(a.workers) as ex:
        offm = list(ex.map(off_metrics, [pairs[k]["off"] for k in keys], chunksize=8))
        aon = list(ex.map(auc, [pairs[k]["on"] for k in keys], chunksize=8))
        aoff = list(ex.map(auc, [pairs[k]["off"] for k in keys], chunksize=8))
    cells = defaultdict(list)
    for k, m, x, y in zip(keys, offm, aon, aoff):
        if m is None or not (math.isfinite(x) and math.isfinite(y)):
            continue
        cells[k[0]].append({"seed": k[1], "d": x - y, "auc_off": y, **{kk: v for kk, v in m.items() if kk != "run"}})
    out = {"status": "exploratory. Pre-specified (STAGE2_PLAN): spearman_d_vs_rel_center_grad_unbiased.whole only; "
                     "all .early variants, KL, tail and AUC(off)-vs-KL associations are post hoc", "cells": {}}
    for c, rows in sorted(cells.items()):
        d = [r["d"] for r in rows]
        res = {"n": len(rows), "mean_d": float(np.mean(d)),
               "nonfinite_metric_values_dropped": int(sum(r.get("nonfinite_dropped", 0) for r in rows))}
        for k in METRICS:
            for w in ("whole", "early"):
                res[f"spearman_d_vs_{k}.{w}"] = spearman([r[f"{k}.{w}"] for r in rows], d)
        res["spearman_aucoff_vs_kl_q_p_mean.early"] = spearman([r["kl_q_p_mean.early"] for r in rows],
                                                               [r["auc_off"] for r in rows])
        # [PH, added after review] how much of rho(d, .) is inherited from -AUC(off): d = AUC(on) - AUC(off)
        res["spearman_d_vs_aucoff"] = spearman([r["auc_off"] for r in rows], d)
        res["spearman_aucon_vs_kl_q_p_mean.early"] = spearman([r["kl_q_p_mean.early"] for r in rows],
                                                              [r["d"] + r["auc_off"] for r in rows])
        for k in ("kl_q_p_mean.early", "rel_center_grad_unbiased.whole"):
            res[f"partial_spearman_d_vs_{k}_given_aucoff"] = partial_spearman([r[k] for r in rows], d,
                                                                              [r["auc_off"] for r in rows])
        out["cells"][c] = res
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for c, r in out["cells"].items():
        s1 = r["spearman_d_vs_rel_center_grad_unbiased.whole"]
        s2 = r["spearman_d_vs_kl_q_p_mean.early"]
        s3 = r["spearman_aucoff_vs_kl_q_p_mean.early"]
        f = lambda s: f"{s.get('rho', float('nan')):+.2f} (p={s.get('p', float('nan')):.3g})"  # noqa: E731
        print(f"{c:42s} n={r['n']:3d} d={r['mean_d']:+8.1f}  rho(d,relc)={f(s1)}  rho(d,KLearly)={f(s2)}  "
              f"rho(AUCoff,KLearly)={f(s3)}")


if __name__ == "__main__":
    main()
