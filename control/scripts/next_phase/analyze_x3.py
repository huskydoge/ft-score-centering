#!/usr/bin/env python
"""Analysis of the exploratory X3 experiment (configs/next_phase_x3/X3_DESIGN.md).

X3a: Hopper L4 c1 N, both arms at actor_lr 5e-4, seeds 800-999. Paired d(5e-4) with a t CI, a bootstrap CI and the MC
     sign-flip p (sc_rl.next_phase.stats.summarize). The readings are fixed in the design. Contrasts:
     * d(5e-4) - d(1e-3, Stage 1 F1), Welch;
     * unpaired arm checks against the lr-confirm and Stage 1 arms;
     * secondary endpoints, and the unstable indicator.
X3b: Lunar L16 c1 N lr sweep (both arms, seeds 0-9, tuning eval). Descriptive table.

Usage: .venv/bin/python scripts/next_phase/analyze_x3.py [--out results/next_phase_x3/analysis/x3.json] [--allow-partial]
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
X3 = ROOT / "results" / "next_phase_x3" / "runs"
NP = ROOT / "results" / "next_phase" / "runs"
LR = ROOT / "results" / "next_phase_lr" / "runs"
DELTA = 56.50957265626965
TERMINAL_FAIL = ("numerical_failure", "error", "budget_censored")    # lr_followup convention (review fix)
KEYS = ("undisc_auc", "final_return", "det_final_return", "return_at_10pct", "return_at_50pct", "disc_auc")
GRID = ("5e-4", "1e-3", "2e-3", "4e-3", "8e-3")


def arm(root: Path, pattern: str, seeds) -> tuple[dict, dict]:
    """{seed: summary} for complete runs and {seed: state} for terminal non-complete ones."""
    from sc_rl.followup.analysis import load, summarize

    ok, bad = {}, {}
    for s in seeds:
        rd = root / pattern.format(s=s)
        st = rd / "status.json"
        if not st.exists():
            continue
        state = json.load(open(st))["state"]
        if state == "complete":
            sm = summarize(load(rd))
            sm["unstable"] = unstable(rd, root)
            ok[s] = sm
        elif state in TERMINAL_FAIL:             # unfinished states (running, retry_pending, interrupted) are not failures
            bad[s] = state
    return ok, bad


J_RANDOM = {"hopper": 15.530130371003093, "lunar": -189.25150016351404}   # the frozen NP references


def unstable(rd: Path, root: Path):
    from sc_rl.followup.analysis import load
    from sc_rl.next_phase import stats as ST

    task = "hopper" if ".hopper." in rd.name else "lunar"
    u = ST.unstable(load(rd)["evals"], J_RANDOM[task])
    return float("nan") if u is None else float(u)


def welch(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = float(sst.t.ppf(0.975, df) * se)
    m = float(a.mean() - b.mean())
    return {"diff": m, "ci": [m - h, m + h], "se": se, "df": df, "n_a": int(len(a)), "n_b": int(len(b))}


def reading(s: dict) -> list[str]:
    lo, hi = s["t_ci"]
    out = []
    if lo > 0:
        out.append("benefit")
    if hi < 0:
        out.append("harm")
    if -DELTA < lo and hi < DELTA:
        out.append("equivalent")
    return out or ["inconclusive"]


def x3a() -> dict:
    from sc_rl.next_phase import stats as ST

    xo, xo_bad = arm(X3, "fu.np_x3.hopper.tis_gae.L4.c1.N.K16.lr5e-4.s{s}", range(800, 1000))
    xn, xn_bad = arm(X3, "fu.np_x3.hopper.tis_gae_sc.L4.c1.N.K16.lr5e-4.s{s}", range(800, 1000))
    so, _ = arm(NP, "fu.np_B.hopper.tis_gae.L4.c1.N.K16.s{s}", range(300, 500))
    sn, _ = arm(NP, "fu.np_B.hopper.tis_gae_sc.L4.c1.N.K16.s{s}", range(300, 500))
    lo, _ = arm(LR, "fu.np_lr.hopper.tis_gae.L4.c1.N.K16.lr5e-4.s{s}", range(500, 700))
    ln, _ = arm(LR, "fu.np_lr.hopper.tis_gae_sc.L4.c1.N.K16.lr1e-3.s{s}", range(500, 700))
    res = {"n": {"x3_off": len(xo), "x3_on": len(xn), "s1_off": len(so), "s1_on": len(sn), "lr_off": len(lo),
                 "lr_on": len(ln)},
           "failed": {"off": xo_bad, "on": xn_bad}, "endpoints": {}}
    for key in KEYS + ("unstable",):
        px = sorted(s for s in set(xo) & set(xn) if math.isfinite(xo[s][key]) and math.isfinite(xn[s][key]))
        ps = sorted(s for s in set(so) & set(sn) if math.isfinite(so[s][key]) and math.isfinite(sn[s][key]))
        pl = sorted(s for s in set(lo) & set(ln) if math.isfinite(lo[s][key]) and math.isfinite(ln[s][key]))
        if len(px) < 3:
            continue
        dx = np.array([xn[s][key] - xo[s][key] for s in px])
        ds = np.array([sn[s][key] - so[s][key] for s in ps])
        dl = np.array([ln[s][key] - lo[s][key] for s in pl])
        primary = key == "undisc_auc"
        e = {"d_x3_5e-4": ST.summarize(dx, delta=DELTA, flips=1_000_000 if primary else 0),
             "d_stage1_1e-3": ST.summarize(ds, delta=DELTA, flips=0),
             "d_lrconfirm_on1e-3_off5e-4": ST.summarize(dl, delta=DELTA, flips=0),
             "d_x3_minus_d_stage1": welch(dx, ds),
             "x3off_minus_lroff (both 5e-4, replication)": welch([xo[s][key] for s in px], [lo[s][key] for s in pl]),
             "x3off5e-4_minus_s1off1e-3": welch([xo[s][key] for s in px], [so[s][key] for s in ps]),
             "x3on5e-4_minus_s1on1e-3": welch([xn[s][key] for s in px], [sn[s][key] for s in ps]),
             "x3on5e-4_minus_lron1e-3": welch([xn[s][key] for s in px], [ln[s][key] for s in pl]),
             # [PH] unpaired lr-confirm arms against the Stage 1 arms (added after review: cited in SC_CONCLUSIONS §3.2)
             "lroff5e-4_minus_s1off1e-3": welch([lo[s][key] for s in pl], [so[s][key] for s in ps]),
             "lron1e-3_minus_s1on1e-3": welch([ln[s][key] for s in pl], [sn[s][key] for s in ps]),
             "arm_means": {"x3_off_5e-4": float(np.mean([xo[s][key] for s in px])),
                           "x3_on_5e-4": float(np.mean([xn[s][key] for s in px])),
                           "s1_off_1e-3": float(np.mean([so[s][key] for s in ps])),
                           "s1_on_1e-3": float(np.mean([sn[s][key] for s in ps])),
                           "lr_off_5e-4": float(np.mean([lo[s][key] for s in pl])),
                           "lr_on_1e-3": float(np.mean([ln[s][key] for s in pl]))}}
        if primary:
            e["reading"] = reading(e["d_x3_5e-4"])
            e["sensitivity_worst_rank"] = worst_rank(xo, xn, xo_bad, xn_bad)
        res["endpoints"][key] = e
    return res


def worst_rank(xo, xn, xo_bad, xn_bad):
    from sc_rl.next_phase import stats as ST

    seeds = sorted((set(xo) | set(xo_bad)) & (set(xn) | set(xn_bad)))
    a = {s: xo[s]["undisc_auc"] if s in xo else float("nan") for s in seeds}
    b = {s: xn[s]["undisc_auc"] if s in xn else float("nan") for s in seeds}
    try:
        return ST.worst_rank_test(b, a)
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def x3b() -> dict:
    from sc_rl.next_phase import stats as ST

    out = {}
    for lr in GRID:
        o, ob = arm(X3, f"fu.pilot_stress.lunar.tis_gae.L16.c1.N.lr{lr}.s{{s}}", range(10))
        n, nb = arm(X3, f"fu.pilot_stress.lunar.tis_gae_sc.L16.c1.N.lr{lr}.s{{s}}", range(10))
        row = {"n_off": len(o), "n_on": len(n), "failed_off": ob, "failed_on": nb}
        for key in ("undisc_auc", "final_return", "det_final_return", "unstable"):
            for nm, A in (("off", o), ("on", n)):
                v = np.array([A[s][key] for s in A if math.isfinite(A[s][key])])
                row[f"{key}_{nm}"] = {"mean": float(v.mean()) if len(v) else None,
                                      "se": float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else None}
            ps = sorted(s for s in set(o) & set(n) if math.isfinite(o[s][key]) and math.isfinite(n[s][key]))
            if len(ps) >= 3:
                d = np.array([n[s][key] - o[s][key] for s in ps])
                sm = ST.summarize(d, delta=17.988964478165354, flips=0)
                row[f"{key}_d"] = {"mean": sm["mean"], "t_ci": sm["t_ci"], "n": sm["n"]}
        out[lr] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "next_phase_x3" / "analysis" / "x3.json"))
    a = ap.parse_args()
    res = {"x3a": x3a(), "x3b": x3b(), "design": "configs/next_phase_x3/X3_DESIGN.md", "status": "exploratory"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    A = res["x3a"]
    print("X3a n:", A["n"], "failed:", {k: len(v) for k, v in A["failed"].items()})
    for key, e in A["endpoints"].items():
        d = e["d_x3_5e-4"]
        print(f"[{key}] d(5e-4) {d['mean']:+.2f} CI [{d['t_ci'][0]:+.2f}, {d['t_ci'][1]:+.2f}] n={d['n']}"
              + (f" p={d.get('sign_flip', {}).get('p')} reading={e.get('reading')}" if key == "undisc_auc" else ""))
        print(f"     d(1e-3 S1) {e['d_stage1_1e-3']['mean']:+.2f}; d(on1e-3/off5e-4 lr) "
              f"{e['d_lrconfirm_on1e-3_off5e-4']['mean']:+.2f}; d_x3 - d_s1 {e['d_x3_minus_d_stage1']['diff']:+.2f} "
              f"[{e['d_x3_minus_d_stage1']['ci'][0]:+.2f}, {e['d_x3_minus_d_stage1']['ci'][1]:+.2f}]")
        print("     arm means:", {k: round(v, 2) for k, v in e["arm_means"].items()})
        for k in ("x3off_minus_lroff (both 5e-4, replication)", "x3on5e-4_minus_s1on1e-3", "x3on5e-4_minus_lron1e-3",
                  "x3off5e-4_minus_s1off1e-3"):
            w = e[k]
            print(f"     {k}: {w['diff']:+.2f} [{w['ci'][0]:+.2f}, {w['ci'][1]:+.2f}]")
    print("X3b (Lunar lr sweep, AUC mean±se off | on | d [CI]):")
    for lr, r in res["x3b"].items():
        o, n, d = r["undisc_auc_off"], r["undisc_auc_on"], r.get("undisc_auc_d")
        if o["mean"] is None or n["mean"] is None:
            print(f"  {lr}: n_off={r['n_off']} n_on={r['n_on']}")
            continue
        print(f"  {lr}: {o['mean']:.1f}±{o['se'] or 0:.1f} | {n['mean']:.1f}±{n['se'] or 0:.1f} | "
              + (f"{d['mean']:+.1f} [{d['t_ci'][0]:+.1f}, {d['t_ci'][1]:+.1f}] n={d['n']}" if d else "-")
              + f"   final off {r['final_return_off']['mean']:.1f} on {r['final_return_on']['mean']:.1f}")


if __name__ == "__main__":
    main()
