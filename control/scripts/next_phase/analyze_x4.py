#!/usr/bin/env python
"""Analysis of the pre-registered follow-up X4 (configs/next_phase_x4/X4_DESIGN.md).  Frozen (sha256 in
configs/next_phase_x4/x4_manifest.json, together with the library code it calls) before the first X4 run.

Family X4, Holm over 3 tests (a test with < 3 complete pairs enters as p = 1 and reads "not evaluable"):
  H1  Lunar  d = AUC(on, 4e-3) - AUC(off, 1e-3)    each arm at its house-rule lr (X3b pilot)
  H2  Lunar  d = AUC(on, 4e-3) - AUC(off, 4e-3)    equal high lr
  H3  Hopper d = AUC(on, 2e-3) - AUC(off, 2e-3)    equal high lr
Each: MC sign-flip p (1e6 flips, seed 12345, two-sided), 95 % paired-t CI, bootstrap CI (sc_rl.next_phase.stats).
Readings: benefit / harm (Holm p < 0.05 with the sign of d), equivalent (t CI inside +-delta), else inconclusive.
Sensitivity S1 (outside the family; CI + unadjusted sign-flip p): Lunar AUC(on, 4e-3) - AUC(off, 2e-3).
Secondaries (CI only): final_return, det_final_return, return_at_10pct, return_at_50pct, disc_auc, unstable; return
endpoints also in % of the PPO-random AUC gap G = 20 delta (a common unit, not a final-return gap).
Descriptive: paired within-seed contrasts of the Lunar SC-off arms, unpaired Welch contrasts across seed sets, and
per-arm whole-run KL(q||p) / tail mass from metrics.jsonl.
Run audit: each run's recorded code hash must be b3cf11b98b07e996 and its config hash the frozen manifest's;
mismatching runs are reported and excluded.

Usage: .venv/bin/python scripts/next_phase/analyze_x4.py [--out results/next_phase_x4/analysis/x4.json] [--allow-partial]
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
X4 = ROOT / "results" / "next_phase_x4" / "runs"
NP = ROOT / "results" / "next_phase" / "runs"
LR = ROOT / "results" / "next_phase_lr" / "runs"
X3 = ROOT / "results" / "next_phase_x3" / "runs"
MANIFEST = ROOT / "configs" / "next_phase_x4" / "x4_manifest.json"
CODE = "b3cf11b98b07e996"
DELTA = {"lunar": 17.988964478165354, "hopper": 56.50957265626965}           # frozen NP margins
J_RANDOM = {"hopper": 15.530130371003093, "lunar": -189.25150016351404}     # frozen NP references
GAP = {t: 20.0 * d for t, d in DELTA.items()}                                # PPO-random AUC gap (common unit)
TERMINAL_FAIL = ("numerical_failure", "error", "budget_censored")
KEYS = ("undisc_auc", "final_return", "det_final_return", "return_at_10pct", "return_at_50pct", "disc_auc")
RETURN_UNITS = ("undisc_auc", "final_return", "det_final_return", "return_at_10pct", "return_at_50pct")
SEEDS = range(1000, 1040)
PAT = {"L-off-1e-3": "fu.np_x4.lunar.tis_gae.L16.c1.N.lr1e-3.s{s}",
       "L-off-2e-3": "fu.np_x4.lunar.tis_gae.L16.c1.N.lr2e-3.s{s}",
       "L-off-4e-3": "fu.np_x4.lunar.tis_gae.L16.c1.N.lr4e-3.s{s}",
       "L-on-4e-3": "fu.np_x4.lunar.tis_gae_sc.L16.c1.N.lr4e-3.s{s}",
       "H-off-2e-3": "fu.np_x4.hopper.tis_gae.L4.c1.N.K16.lr2e-3.s{s}",
       "H-on-2e-3": "fu.np_x4.hopper.tis_gae_sc.L4.c1.N.K16.lr2e-3.s{s}"}
TESTS = {"H1": ("lunar", "L-on-4e-3", "L-off-1e-3", "Lunar, each arm at its house-rule lr: on@4e-3 - off@1e-3"),
         "H2": ("lunar", "L-on-4e-3", "L-off-4e-3", "Lunar, equal high lr: on@4e-3 - off@4e-3"),
         "H3": ("hopper", "H-on-2e-3", "H-off-2e-3", "Hopper, equal high lr: on@2e-3 - off@2e-3")}
SENSITIVITY = {"S1": ("lunar", "L-on-4e-3", "L-off-2e-3", "Lunar sensitivity: on@4e-3 - off@2e-3")}
WITHIN = {"lunar_off4e-3_minus_off1e-3": ("lunar", "L-off-4e-3", "L-off-1e-3"),
          "lunar_off2e-3_minus_off1e-3": ("lunar", "L-off-2e-3", "L-off-1e-3"),
          "lunar_off4e-3_minus_off2e-3": ("lunar", "L-off-4e-3", "L-off-2e-3")}


def _task(name: str) -> str:
    return "hopper" if ".hopper." in name else "lunar"


def frozen_config_hashes() -> dict:
    if not MANIFEST.exists():
        return {}
    return {r["run_id"]: r["config_hash"] for r in json.load(open(MANIFEST))["runs"]}


def audit_problem(rd: Path, frozen: dict | None) -> str | None:
    """X4 runs only: recorded code hash and config hash against the frozen manifest."""
    from sc_rl.utils import sha256_obj

    if frozen is None:
        return None
    mp = rd / "manifest.json"
    if not mp.exists():
        return "run manifest missing"
    man = json.load(open(mp))
    if man.get("code_hash") != CODE:
        return f"code hash {man.get('code_hash')} != {CODE}"
    want = frozen.get(rd.name)
    if want is None:
        return "run id not in the frozen manifest"
    if sha256_obj(man["config"]) != want:
        return "config hash differs from the frozen manifest"
    return None


def arm(root: Path, pattern: str, seeds, frozen: dict | None = None) -> tuple[dict, dict, list, dict]:
    """({seed: summary} complete, {seed: state} terminal failures, [seeds not terminal], {seed: audit problem})."""
    from sc_rl.followup.analysis import load, summarize
    from sc_rl.next_phase import stats as ST

    ok, bad, pending, excluded = {}, {}, [], {}
    for s in seeds:
        rd = root / pattern.format(s=s)
        st = rd / "status.json"
        if not st.exists():
            pending.append(s)
            continue
        state = json.load(open(st))["state"]
        if state == "complete":
            prob = audit_problem(rd, frozen)
            if prob:
                excluded[s] = prob
                continue
            run = load(rd)
            sm = summarize(run)
            u = ST.unstable(run["evals"], J_RANDOM[_task(rd.name)])
            sm["unstable"] = float("nan") if u is None else float(u)
            sm["kl"] = whole_run_metric(rd, "kl_q_p_mean")
            sm["tail"] = whole_run_metric(rd, "tail_mass")
            ok[s] = sm
        elif state in TERMINAL_FAIL:
            bad[s] = state
        else:
            pending.append(s)
    return ok, bad, pending, excluded


def whole_run_metric(rd: Path, name: str) -> float:
    """Mean over learner updates of a logged metric (descriptive; NaN if not logged)."""
    p = rd / "metrics.jsonl"
    if not p.exists():
        return float("nan")
    vals = []
    with open(p) as f:
        for line in f:
            v = json.loads(line).get(name)
            if isinstance(v, (int, float)) and math.isfinite(v):
                vals.append(float(v))
    return float(np.mean(vals)) if vals else float("nan")


def welch(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return {"diff": float("nan"), "ci": [float("nan"), float("nan")], "n_a": int(len(a)), "n_b": int(len(b))}
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else float("inf")
    h = float(sst.t.ppf(0.975, df) * se)
    m = float(a.mean() - b.mean())
    return {"diff": m, "ci": [m - h, m + h], "se": se, "df": df, "n_a": int(len(a)), "n_b": int(len(b))}


def holm_fixed(p: dict) -> dict:
    """Holm over the frozen family size; a member without an evaluable test enters as p = 1."""
    q = {k: (v if v is not None and math.isfinite(v) else 1.0) for k, v in p.items()}
    order = sorted(q, key=lambda k: q[k])
    m, run, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * q[k]))
        out[k] = run
    return out


def pct(x: float, task: str) -> float:
    return 100.0 * x / GAP[task]


def paired_endpoint(A: dict, B: dict, key: str, task: str, flips: int) -> dict | None:
    from sc_rl.next_phase import stats as ST

    ps = sorted(s for s in set(A) & set(B) if math.isfinite(A[s][key]) and math.isfinite(B[s][key]))
    if len(ps) < 3:
        return None
    d = np.array([A[s][key] - B[s][key] for s in ps])
    sm = ST.summarize(d, delta=DELTA[task], flips=flips)
    sm["seeds"] = ps
    sm["arm_mean_a"] = float(np.mean([A[s][key] for s in ps]))
    sm["arm_mean_b"] = float(np.mean([B[s][key] for s in ps]))
    if key in RETURN_UNITS:
        sm["pct_of_gap"] = {"mean": pct(sm["mean"], task), "t_ci": [pct(sm["t_ci"][0], task), pct(sm["t_ci"][1], task)]}
        if key != "return_at_10pct":
            J = J_RANDOM[task]
            sm["arm_score_pct"] = {"a": pct(sm["arm_mean_a"] - J, task), "b": pct(sm["arm_mean_b"] - J, task)}
    return sm


def reading(sm: dict | None, p_holm: float, task: str) -> list[str]:
    if sm is None:
        return ["not evaluable"]
    lo, hi = sm["t_ci"]
    out = []
    if p_holm < 0.05 and sm["mean"] > 0:
        out.append("benefit")
    if p_holm < 0.05 and sm["mean"] < 0:
        out.append("harm")
    if -DELTA[task] < lo and hi < DELTA[task]:
        out.append("equivalent")
    return out or ["inconclusive"]


def worst_rank(A, B, Abad, Bbad):
    """worst_rank_test(a = SC-on arm, b = SC-off arm), as in analyze.py / analyze_x3.py."""
    from sc_rl.next_phase import stats as ST

    seeds = sorted((set(A) | set(Abad)) & (set(B) | set(Bbad)))
    a = {s: A[s]["undisc_auc"] if s in A else float("nan") for s in seeds}
    b = {s: B[s]["undisc_auc"] if s in B else float("nan") for s in seeds}
    try:
        return ST.worst_rank_test(a, b)
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def contrast_block(arms: dict, spec: tuple, primary_flips: int, all_flips: bool = False) -> dict:
    task, ka, kb, desc = spec
    A, Abad, _, _ = arms[ka]
    B, Bbad, _, _ = arms[kb]
    e = {"description": desc, "task": task, "a": ka, "b": kb, "endpoints": {}}
    for key in KEYS + ("unstable",):
        fl = primary_flips if key == "undisc_auc" else 0
        sm = paired_endpoint(A, B, key, task, fl)
        if sm is not None:
            e["endpoints"][key] = sm
    e["sensitivity_worst_rank"] = worst_rank(A, B, Abad, Bbad)
    e["mechanism"] = {f"{k}_{arm_}": float(np.nanmean([v[k] for v in X.values()])) if X else float("nan")
                      for arm_, X in (("a", A), ("b", B)) for k in ("kl", "tail")}
    return e


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "next_phase_x4" / "analysis" / "x4.json"))
    ap.add_argument("--allow-partial", action="store_true", help="analyse although some X4 runs are not terminal")
    a = ap.parse_args()

    frozen = frozen_config_hashes() or None          # None: no manifest (pre-freeze simulation); audit skipped
    arms = {k: arm(X4, p, SEEDS, frozen) for k, p in PAT.items()}
    pending = {k: v[2] for k, v in arms.items() if v[2]}
    if pending and not a.allow_partial:
        print(f"[refuse] runs not terminal: { {k: len(v) for k, v in pending.items()} } (use --allow-partial)")
        return 2
    res = {"design": "configs/next_phase_x4/X4_DESIGN.md", "status": "pre-registered follow-up [P]",
           "interim": bool(pending), "pending": {k: len(v) for k, v in pending.items()},
           "manifest_present": bool(frozen),
           "n": {k: len(v[0]) for k, v in arms.items()}, "failed": {k: v[1] for k, v in arms.items()},
           "audit_excluded": {k: v[3] for k, v in arms.items() if v[3]},
           "constants": {"delta": DELTA, "J_random": J_RANDOM, "gap": GAP}, "tests": {}, "sensitivity": {},
           "within_seed_descriptive": {}}

    raw_p = {}
    for h, spec in TESTS.items():
        e = contrast_block(arms, spec, 1_000_000)
        prim = e["endpoints"].get("undisc_auc")
        raw_p[h] = prim["sign_flip"]["p"] if prim else float("nan")
        res["tests"][h] = e
    adj = holm_fixed(raw_p)
    for h, e in res["tests"].items():
        e["p_raw"], e["p_holm"] = raw_p[h], adj[h]
        e["reading"] = reading(e["endpoints"].get("undisc_auc"), adj[h], e["task"])
    for h, spec in SENSITIVITY.items():
        e = contrast_block(arms, spec, 1_000_000)
        prim = e["endpoints"].get("undisc_auc")
        e["p_unadjusted"] = prim["sign_flip"]["p"] if prim else float("nan")
        res["sensitivity"][h] = e
    for name, (task, ka, kb) in WITHIN.items():
        A, B = arms[ka][0], arms[kb][0]
        res["within_seed_descriptive"][name] = {k: sm for k in ("undisc_auc", "final_return", "det_final_return",
                                                               "unstable")
                                                if (sm := paired_endpoint(A, B, k, task, 0)) is not None}

    # descriptive unpaired contrasts across seed sets (Welch, CI only)
    s1_l_off = arm(NP, "fu.np_A.lunar.tis_gae.L16.c1.N.s{s}", range(300, 380))[0]
    s1_l_on = arm(NP, "fu.np_A.lunar.tis_gae_sc.L16.c1.N.s{s}", range(300, 380))[0]
    s1_h_off = arm(NP, "fu.np_B.hopper.tis_gae.L4.c1.N.K16.s{s}", range(300, 500))[0]
    s1_h_on = arm(NP, "fu.np_B.hopper.tis_gae_sc.L4.c1.N.K16.s{s}", range(300, 500))[0]
    lr_h_off = arm(LR, "fu.np_lr.hopper.tis_gae.L4.c1.N.K16.lr5e-4.s{s}", range(500, 700))[0]
    x3b_on4 = arm(X3, "fu.pilot_stress.lunar.tis_gae_sc.L16.c1.N.lr4e-3.s{s}", range(10))[0]
    x3b_off4 = arm(X3, "fu.pilot_stress.lunar.tis_gae.L16.c1.N.lr4e-3.s{s}", range(10))[0]
    x3b_off1 = arm(X3, "fu.pilot_stress.lunar.tis_gae.L16.c1.N.lr1e-3.s{s}", range(10))[0]
    lrp_on2 = arm(LR, "fu.pilot_stress.hopper.tis_gae_sc.L4.c1.N.K16.lr2e-3.s{s}", range(10))[0]
    lrp_off2 = arm(LR, "fu.pilot_stress.hopper.tis_gae.L4.c1.N.K16.lr2e-3.s{s}", range(10))[0]

    def vals(X, key):
        return [v[key] for v in X.values()]

    def dvals(A, B, key):
        return [A[s][key] - B[s][key] for s in sorted(set(A) & set(B))
                if math.isfinite(A[s][key]) and math.isfinite(B[s][key])]

    L1, L4o, L4n = arms["L-off-1e-3"][0], arms["L-off-4e-3"][0], arms["L-on-4e-3"][0]
    Ho, Hn = arms["H-off-2e-3"][0], arms["H-on-2e-3"][0]
    desc = {}
    for key in ("undisc_auc", "final_return", "det_final_return"):
        desc[key] = {
            "x4_lunar_off1e-3_minus_stage1_lunar_c1N_off1e-3 (replication)": welch(vals(L1, key), vals(s1_l_off, key)),
            "x4_lunar_on4e-3_minus_stage1_lunar_c1N_on1e-3": welch(vals(L4n, key), vals(s1_l_on, key)),
            "d_H2_minus_d_stage1_lunar_c1N (lr x SC)": welch(dvals(L4n, L4o, key), dvals(s1_l_on, s1_l_off, key)),
            "d_H3_minus_d_stage1_hopper_c1N (lr x SC)": welch(dvals(Hn, Ho, key), dvals(s1_h_on, s1_h_off, key)),
            "d_H1_minus_pilot_d_on4e-3_off1e-3 (shrinkage)": welch(dvals(L4n, L1, key), dvals(x3b_on4, x3b_off1, key)),
            "d_H2_minus_pilot_d_4e-3 (shrinkage)": welch(dvals(L4n, L4o, key), dvals(x3b_on4, x3b_off4, key)),
            "d_H3_minus_pilot_d_2e-3 (shrinkage)": welch(dvals(Hn, Ho, key), dvals(lrp_on2, lrp_off2, key)),
            "x4_hopper_off2e-3_minus_stage1_hopper_off1e-3": welch(vals(Ho, key), vals(s1_h_off, key)),
            "x4_hopper_on2e-3_minus_stage1_hopper_off1e-3": welch(vals(Hn, key), vals(s1_h_off, key)),
            "x4_hopper_on2e-3_minus_stage1_hopper_on1e-3": welch(vals(Hn, key), vals(s1_h_on, key)),
            "x4_hopper_on2e-3_minus_lrconfirm_off5e-4": welch(vals(Hn, key), vals(lr_h_off, key)),
        }
        for name, v in desc[key].items():
            task = "hopper" if "hopper" in name or "H3" in name else "lunar"
            if key in RETURN_UNITS and math.isfinite(v["diff"]):
                v["pct_of_gap"] = {"diff": pct(v["diff"], task), "ci": [pct(v["ci"][0], task), pct(v["ci"][1], task)]}
    res["descriptive_unpaired"] = desc
    res["arm_means"] = {k: {key: (float(np.nanmean(vals(v[0], key))) if v[0] else float("nan"))
                            for key in KEYS + ("unstable", "kl", "tail")} for k, v in arms.items()}

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print(f"X4 n: {res['n']}  failed: { {k: len(v) for k, v in res['failed'].items()} }  pending: {res['pending']}"
          f"  audit-excluded: { {k: len(v) for k, v in res['audit_excluded'].items()} }")
    for h, e in list(res["tests"].items()) + list(res["sensitivity"].items()):
        p = e["endpoints"].get("undisc_auc")
        if p is None:
            print(f"{h} {e['description']}: not evaluable")
            continue
        tail = (f"p={e['p_raw']:.2g} holm={e['p_holm']:.2g} -> {e['reading']}" if h in res["tests"]
                else f"p(unadjusted)={e['p_unadjusted']:.2g}")
        print(f"{h} {e['description']}: d {p['mean']:+.1f} [{p['t_ci'][0]:+.1f}, {p['t_ci'][1]:+.1f}] "
              f"({p['pct_of_gap']['mean']:+.1f} % of gap) n={p['n']} {tail}")
        for key in ("final_return", "det_final_return", "unstable"):
            s = e["endpoints"].get(key)
            if s:
                print(f"     {key}: {s['mean']:+.2f} [{s['t_ci'][0]:+.2f}, {s['t_ci'][1]:+.2f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
