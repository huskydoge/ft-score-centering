#!/usr/bin/env python
"""Analysis of the exploratory X1 experiment (configs/next_phase_x/X_DESIGN.md): Hopper L4 c = 1 with a better
critic (N+ = critic_epochs 16). Exploratory: this script reports estimates and CIs. The sign-flip p is descriptive.

* d(N+) = AUC(on) - AUC(off), paired by seed (seeds 700-799). Reported with a paired-t CI, a bootstrap CI and the MC
  sign-flip p (sc_rl.next_phase.stats.summarize, the NP Stage 1 conventions).
* d(N+) - d(N): N is Stage 1's hopper.tis_gae.L4.c1.N cell (seeds 300-499). The seed sets differ, so this uses a
  Welch 95 % CI.
* Practical, unpaired Welch contrasts: N+ SC-off minus N SC-off, and N+ SC-off minus N SC-on.
* Secondary endpoints (final return, deterministic final return) are reported the same way.
* Drift: S per arm from the frozen G2 statistic (sc_rl.next_phase.drift) on diag_050 and diag_090 of seeds 700-709,
  compared with the same quantity for Stage 1 N, seeds 300-309.

Usage: .venv/bin/python scripts/next_phase/analyze_x1.py [--workers 4] [--out results/next_phase_x/analysis/x1.json]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats as sst

ROOT = Path(__file__).resolve().parents[2]
X = ROOT / "results" / "next_phase_x" / "runs"
NP = ROOT / "results" / "next_phase" / "runs"
DELTA = 56.50957265626965


def arm(root: Path, method: str, tag: str, block: str, seeds) -> dict:
    from sc_rl.followup.analysis import load, summarize

    out = {}
    for s in seeds:
        rd = root / f"fu.{block}.hopper.{method}.L4.{tag}.s{s}"
        if not (rd / "status.json").exists() or json.load(open(rd / "status.json"))["state"] != "complete":
            continue
        out[s] = summarize(load(rd))
    return out


def welch(a, b, delta: float | None = DELTA) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = float(sst.t.ppf(0.975, df) * se)
    m = float(a.mean() - b.mean())
    out = {"diff": m, "ci": [m - h, m + h], "se": se, "df": df, "n_a": int(len(a)), "n_b": int(len(b))}
    if delta:
        out["diff_over_delta"] = m / delta
    return out


def drift_S(root: Path, block: str, tag: str, seeds, workers: int) -> dict:
    from sc_rl.next_phase import drift as DR

    out = {}
    for method in ("tis_gae", "tis_gae_sc"):
        runs = [root / f"fu.{block}.hopper.{method}.L4.{tag}.s{s}" for s in seeds]
        jobs = [(str(r), n, 4, 1024, 5, True) for r in runs for n in ("diag_050", "diag_090")]
        rows = DR.run_pool(DR.split_checkpoint, jobs, workers=workers)
        for row, j in zip(rows, jobs):
            row["seed"] = int(Path(j[0]).name.rsplit(".s", 1)[1])
        p = DR.pooled(rows, n_boot=10000, lower_q=0.10, seed=0)
        out[method] = {k: p[k] for k in ("S", "x_signed_sqrt_S", "n_checkpoints", "noise_var_ratio_sc_over_base",
                                         "S_by_seed", "skipped")}
        out[method]["S_lb10"] = p.get("bootstrap", {}).get("lower_bound")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "results" / "next_phase_x" / "analysis" / "x1.json"))
    ap.add_argument("--no-drift", action="store_true")
    a = ap.parse_args()
    from sc_rl.next_phase import stats as ST

    xs, ns = range(700, 800), range(300, 500)
    xo, xn = arm(X, "tis_gae", "c1.Nplus.K16", "np_x1", xs), arm(X, "tis_gae_sc", "c1.Nplus.K16", "np_x1", xs)
    no, nn = arm(NP, "tis_gae", "c1.N.K16", "np_B", ns), arm(NP, "tis_gae_sc", "c1.N.K16", "np_B", ns)
    res = {"n_complete": {"x_off": len(xo), "x_on": len(xn), "n_off": len(no), "n_on": len(nn)}, "endpoints": {}}
    for key in ("undisc_auc", "final_return", "det_final_return", "disc_auc", "return_at_50pct"):
        px = sorted(s for s in set(xo) & set(xn) if math.isfinite(xo[s][key]) and math.isfinite(xn[s][key]))
        pn = sorted(s for s in set(no) & set(nn) if math.isfinite(no[s][key]) and math.isfinite(nn[s][key]))
        dx = np.array([xn[s][key] - xo[s][key] for s in px])
        dn = np.array([nn[s][key] - no[s][key] for s in pn])
        dl = DELTA if key == "undisc_auc" else None       # delta is defined for the AUC endpoint only (review fix)
        e = {"d_Nplus": ST.summarize(dx, delta=dl, flips=1_000_000 if key == "undisc_auc" else 0),
             "d_N_stage1": ST.summarize(dn, delta=dl, flips=0),
             "d_Nplus_minus_d_N": welch(dx, dn, dl),
             "Nplus_off_minus_N_off": welch([xo[s][key] for s in px], [no[s][key] for s in pn], dl),
             "Nplus_off_minus_N_on": welch([xo[s][key] for s in px], [nn[s][key] for s in pn], dl),
             "Nplus_on_minus_N_on": welch([xn[s][key] for s in px], [nn[s][key] for s in pn], dl),
             "arm_means": {"Nplus_off": float(np.mean([xo[s][key] for s in px])),
                           "Nplus_on": float(np.mean([xn[s][key] for s in px])),
                           "N_off": float(np.mean([no[s][key] for s in pn])),
                           "N_on": float(np.mean([nn[s][key] for s in pn]))}}
        res["endpoints"][key] = e
    if not a.no_drift:
        res["drift"] = {"Nplus": drift_S(X, "np_x1", "c1.Nplus.K16", range(700, 710), a.workers),
                        "N": drift_S(NP, "np_B", "c1.N.K16", range(300, 310), a.workers)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    e = res["endpoints"]["undisc_auc"]
    print(f"complete: {res['n_complete']}")
    print(f"d(N+) = {e['d_Nplus']['mean']:+.1f} CI {e['d_Nplus']['t_ci']} n={e['d_Nplus']['n']} "
          f"p={e['d_Nplus'].get('sign_flip', {}).get('p')}")
    print(f"d(N)  = {e['d_N_stage1']['mean']:+.1f} CI {e['d_N_stage1']['t_ci']}")
    for k in ("d_Nplus_minus_d_N", "Nplus_off_minus_N_off", "Nplus_off_minus_N_on", "Nplus_on_minus_N_on"):
        print(f"{k}: {e[k]['diff']:+.1f} CI [{e[k]['ci'][0]:+.1f}, {e[k]['ci'][1]:+.1f}]")
    print("arm means:", {k: round(v, 1) for k, v in e["arm_means"].items()})
    if "drift" in res:
        for k, v in res["drift"].items():
            print(k, {m: round(x["S"], 4) for m, x in v.items()})


if __name__ == "__main__":
    main()
