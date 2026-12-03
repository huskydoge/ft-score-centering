"""Stage 0 gates of the next phase (DESIGN.md section 4), computed from the SC-off pilot runs only.

G1 learnability: median over the pilot seeds of the undiscounted eval-return AUC on [0, N] / N (actual eval
    steps, sc_rl.followup.analysis.auc).  (c = 1, N) needs J_rand + 0.5 (A_ref - J_rand); W / Z levels need
    J_rand + 0.25 (A_ref - J_rand) at their own cap; c = 2 N, layer C and V-trace are reported but not gated.  A
    numerically failed pilot counts as -inf in the median (it did not learn); a pilot that is not terminal makes
    its row pending.  If (task, c = 1, N) fails, fallback pilots at c = 1.5 (N, D1, D2, Z) are required; once run,
    c = 1.5 replaces c = 1 in all of that task's c = 1 cells, which are exploratory if 1.5 N fails too.
G2 manipulation check (per task at its c = 1 cap): S = sum corr_sys_sq / sum base_raw^2 pooled over seeds x
    checkpoints with fraction >= 0.1 at full age (realized lag == L), episode U-statistic with each run's own cap,
    Gaussian centre K = 1024 from aux seed 5 (drift.py).  D_k passes iff its 10 % seed-bootstrap quantile
    (10,000 resamples, seed 0) is > 0, S(D_k) >= 2 max(S(N), 0), and D_k passes G1.  W = first passing of
    [D1, D2], else D1 labelled exploratory.  S is reported for every pilot configuration (Z, c = 2, ...).
G3 K rule (Gaussian task, per (lag, cap, algo)): on the N pilots' diag_050 / diag_090 at full age,
    ||g_corr(K) - g_corr(4096)|| / ||g_corr(4096)|| (median over 4 replicates, sc_rl.followup.diagnose.
    gaussian_k_check, cap = the run's own); K = smallest ladder value whose median over checkpoints is <= 1/3,
    else 1024 flagged.  The same K serves every critic level and both arms at that (lag, cap, algo).

The checkpoint work is CPU-heavy and runs in a pool of single-thread processes.  Output: configs/<np>/gates.json
(decisions, `resolved` for planning, per-row summaries, and the sha256 of the matrix, DESIGN.md and
pilot_resolutions.json the gates were computed under) and results/<np>/pilot/gate_checkpoints.json (every
checkpoint row; its sha256 is recorded in gates.json).  Both are frozen inputs of Stage 1: after the freeze the
driver writes a recomputation only to a separate directory (`run_next.py gates --out DIR`).
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np

from ..followup.analysis import auc, curve, load
from ..followup.config import followup_code_hash
from ..followup.schedule import record_extra, status
from ..utils import read_json, sha256_file, write_json
from . import drift
from .plan import Roots, is_continuous, k_key, pilot_key, pilot_plan, seeds_of

TERMINAL_OK = ("complete", "numerical_failure")
PENDING_C1 = ("pending", "fallback_required", "fallback_pending")


def auc_of(results: Path, run_id: str) -> float:
    r = load(Path(results) / "runs" / run_id)
    if r["status"] != "complete" or r["manifest"] is None:
        return float("nan")
    x, y = curve(r["evals"], "undisc_return")
    return auc(x, y, float(r["manifest"]["config"]["nominal_steps"]))


def thresholds(M: dict, task: str) -> dict:
    ref, g = M["next_phase"]["reference"][task], M["next_phase"]["gates"]["G1"]
    J, A = float(ref["J_random"]), float(ref["A_ref"])
    return {"J_random": J, "A_ref": A, "normal": J + float(g["normal_c1_frac"]) * (A - J),
            "weak": J + float(g["weak_frac"]) * (A - J)}


def g1_rule(M: dict, ex: dict) -> str | None:
    """Which threshold gates a pilot configuration: normal for (c=1 incl. fallback, N), weak for D1 / D2 / Z, none
    for c = 2 N, other lags (layer C) and V-trace."""
    if ex["algo"] != "tis_gae" or ex["lag"] != int(M["next_phase"]["lags"][ex["task"]]):
        return None
    if ex["level"] == "N":
        return "normal" if ex["nominal_c"] == 1 else None
    return "weak"


def g1_rows(M: dict, results: Path, pilots) -> dict:
    groups: dict = {}
    for r in pilots:
        groups.setdefault(r.extra["key"], []).append(r)
    out = {}
    for key, rs in groups.items():
        ex = rs[0].extra
        thr = thresholds(M, ex["task"])
        rule = g1_rule(M, ex)
        per, pending = {}, False
        for r in rs:
            st = status(results, r.spec.run_id)
            if st == "complete":
                a = auc_of(results, r.spec.run_id)
                per[str(r.spec.seed)] = {"state": st, "auc": a if math.isfinite(a) else float("-inf"),
                                         **({} if math.isfinite(a) else {"note": "AUC not finite: counted as -inf"})}
            elif st == "numerical_failure":
                per[str(r.spec.seed)] = {"state": st, "auc": float("-inf"), "note": "failed learner: -inf"}
            else:
                per[str(r.spec.seed)] = {"state": st or "not_started"}
                pending = True
        row = {"task": ex["task"], "algo": ex["algo"], "lag": ex["lag"], "cap": ex["cap"], "level": ex["level"],
               "nominal_c": ex["nominal_c"], "fallback": ex["fallback"], "rule": rule, "gated": rule is not None,
               "threshold": thr[rule] if rule else None, "thresholds": thr, "by_seed": per,
               "run_ids": [r.spec.run_id for r in rs]}
        if pending:
            row["state"] = "pending"
        else:
            med = float(np.median([v["auc"] for v in per.values()]))
            row["median_auc"] = med
            row["state"] = ("pass" if med >= thr[rule] else "fail") if rule else "ungated"
        out[key] = row
    return out


def c1_resolution(M: dict, g1: dict, task: str, fallback_planned: bool) -> dict:
    lag, fb = int(M["next_phase"]["lags"][task]), float(M["next_phase"]["pilots"]["fallback_cap"])
    base = g1.get(pilot_key(task, "tis_gae", lag, 1.0, "N"))
    out = {"c1_cap": 1.0, "fallback_cap": fb, "fallback_required": False, "c1_exploratory": False}
    if base is None:
        return {**out, "c1_status": "not_planned", "c1_exploratory": True}
    if base["state"] == "pending":
        return {**out, "c1_status": "pending"}
    if base["state"] == "pass":
        return {**out, "c1_status": "pass", **({"note": "fallback pilots exist but are not used (c = 1 passed)"}
                                                if fallback_planned else {})}
    out["fallback_required"] = True
    f = g1.get(pilot_key(task, "tis_gae", lag, fb, "N")) if fallback_planned else None
    if f is None:
        return {**out, "c1_status": "fallback_required"}
    if f["state"] == "pending":
        return {**out, "c1_status": "fallback_pending"}
    if f["state"] == "pass":
        return {**out, "c1_cap": fb, "c1_status": "fallback_pass"}
    return {**out, "c1_cap": fb, "c1_status": "fallback_fail", "c1_exploratory": True}


def g2_task(M: dict, task: str, c1: dict, g1: dict, S: dict) -> dict:
    g = M["next_phase"]["gates"]["G2"]
    lag, cap = int(M["next_phase"]["lags"][task]), float(c1["c1_cap"])
    cands = list(M["next_phase"]["weak_candidates"])
    kN = pilot_key(task, "tis_gae", lag, cap, "N")
    sN = S.get(kN)
    out = {"cap": cap, "S_N": sN["S"] if sN else None, "candidates": {}}
    pending = c1["c1_status"] in PENDING_C1 or (sN is not None and sN["state"] == "pending")
    for lv in cands:
        k = pilot_key(task, "tis_gae", lag, cap, lv)
        s, gg = S.get(k), g1.get(k)
        if s is None or gg is None or sN is None:
            out["candidates"][lv] = {"pass": False, "why": "no pilot for this level or for N at this cap"}
            continue
        if s["state"] == "pending" or gg["state"] == "pending":
            pending = True
            out["candidates"][lv] = {"pass": None, "why": "pending"}
            continue
        lb = s.get("bootstrap", {}).get("lower_bound", float("nan"))
        ref = float(g["ratio_vs_normal"]) * max(sN["S"], 0.0) if math.isfinite(sN["S"]) else float("nan")
        c = {"lower_bound_gt_0": bool(lb > 0), "S_ge_ratio_x_max_SN_0": bool(s["S"] >= ref),
             "g1_pass": gg["state"] == "pass"}
        out["candidates"][lv] = {"S": s["S"], "lower_bound": lb, "required_S": ref, "conditions": c,
                                 "pass": all(c.values())}
    passing = [lv for lv in cands if out["candidates"][lv].get("pass")]
    if pending:
        out.update({"W": None, "W_passed": False, "W_status": "pending"})
    elif passing:
        out.update({"W": passing[0], "W_passed": True, "W_status": "pass"})
    else:
        out.update({"W": cands[0], "W_passed": False, "W_status": "none_passed"})
    return out


def _job(kind: str, *args):
    """Pool dispatcher (module level, so spawn workers can import it)."""
    if kind == "split":
        return drift.split_checkpoint(*args)
    return k_check_checkpoint(*args)


def k_check_checkpoint(run_dir: str, name: str, lag: int, ladder, k_ref: int, replicates: int) -> dict:
    from ..followup.diagnose import gaussian_k_check

    meta = {"run_id": Path(run_dir).name, "name": name}
    try:
        age = drift.checkpoint_age(Path(run_dir), name)
        if age is None:
            return {**meta, "skip": "missing"}
        meta.update(age)
        if age["realized_lag"] != int(lag):
            return {**meta, "skip": "not_full_age"}
        r = gaussian_k_check(Path(run_dir), name, None, list(ladder), int(k_ref), replicates=int(replicates))
        if r is None:
            return {**meta, "skip": "missing_or_not_gaussian"}
        return {**meta, "ratio": r["ratio"], "ref_norm": r["ref_norm"], "k_ref": r["k_ref"],
                "replicates": r["replicates"]}
    except Exception as e:  # noqa: BLE001
        return {**meta, "skip": f"error: {e!r}"}


def g3_rows(M: dict, pilots, k_rows: list[dict], states: dict) -> dict:
    g = M["next_phase"]["gates"]["G3"]
    ladder, thr = [int(k) for k in g["ladder"]], float(g["ratio_threshold"])
    out = {}
    for key in sorted({r.extra["key"] for r in pilots if is_continuous(M, r.extra["task"]) and r.extra["level"] == "N"}):
        rs = [r for r in pilots if r.extra["key"] == key]
        ex = rs[0].extra
        kk = k_key(ex["task"], ex["algo"], ex["lag"], ex["cap"])
        ids = {r.spec.run_id for r in rs}
        rows = [x for x in k_rows if x["run_id"] in ids]
        use = [x for x in rows if "skip" not in x]
        if any(states[i] not in TERMINAL_OK for i in ids):
            out[kk] = {"status": "pending", "K": None}
            continue
        med = {K: float(np.median([x["ratio"][str(K)] for x in use])) if use else float("nan") for K in ladder}
        ok = [K for K in ladder if med[K] <= thr]
        st = "not_evaluable" if not use else ("satisfied" if ok else "threshold_not_met")
        out[kk] = {"K": ok[0] if ok else int(g["none_pass"]), "flagged": not ok, "status": st,
                   "median_ratio_by_K": {str(K): v for K, v in med.items()}, "n_checkpoints": len(use),
                   "skipped": {s: sum(1 for x in rows if x.get("skip") == s) for s in {x.get("skip") for x in rows} - {None}},
                   "pilot_key": key, "threshold": thr, "rule": "smallest K with median ratio <= threshold, else "
                   f"{g['none_pass']} flagged"}
    return out


def compute_gates(M: dict, roots: Roots, res: dict, workers: int = 16, log=print,
                  rows_file: Path | None = None) -> dict:
    """All three gates from the SC-off pilots under `roots`; writes the checkpoint rows to `rows_file` (default
    results/<np>/pilot/gate_checkpoints.json) and returns the gates.json content (the caller writes it)."""
    t0, c0 = time.time(), sum(os.times()[:4])
    np_ = M["next_phase"]
    results = Path(roots.results)
    tasks = list(np_["lags"])
    every_fb = [r for r in pilot_plan(M, res, fallback_tasks=tasks) if r.extra["fallback"]]
    fb_started = sorted({r.extra["task"] for r in every_fb if status(results, r.spec.run_id) is not None})
    pilots = pilot_plan(M, res, fallback_tasks=fb_started)
    sc_on = [r.spec.run_id for r in pilots if M["methods"][r.spec.method].get("sc")]
    if sc_on:
        raise RuntimeError(f"gates must never read SC-on runs: {sc_on[:3]}")
    states, hashes, cfg_mismatch = {}, {}, []
    for r in pilots:
        rid = r.spec.run_id
        states[rid] = status(results, rid)
        mf = results / "runs" / rid / "manifest.json"
        if mf.exists():
            m = read_json(mf)
            hashes[rid] = m.get("code_hash")
            if m.get("config_hash") != r.config_hash:
                cfg_mismatch.append(rid)
    g1 = g1_rows(M, results, pilots)
    c1 = {t: c1_resolution(M, g1, t, t in fb_started) for t in tasks}
    for t in tasks:
        log(f"G1 {t}: (c=1, N) {c1[t]['c1_status']} -> c1 cap {c1[t]['c1_cap']:g}")
    # checkpoint work: every terminal pilot (episode split at all dense fractions >= min_fraction; K checks)
    g2c, g3c = np_["gates"]["G2"], np_["gates"]["G3"]
    names = [f"diag_{int(round(100 * f)):03d}" for f in np_["pilots"]["diag_fractions"] if f >= float(g2c["min_fraction"])]
    jobs, jmeta = [], []
    for r in pilots:
        if states[r.spec.run_id] not in TERMINAL_OK:
            continue
        rd = str(results / "runs" / r.spec.run_id)
        if is_continuous(M, r.extra["task"]) and r.extra["level"] == "N":
            for nm in g3c["checkpoint_names"]:
                jobs.append(("k", rd, nm, r.extra["lag"], list(g3c["ladder"]), int(g3c["reference_k"]),
                             int(g3c["replicates"])))
                jmeta.append(r)
    nk = len(jobs)
    for r in pilots:
        if states[r.spec.run_id] not in TERMINAL_OK:
            continue
        rd = str(results / "runs" / r.spec.run_id)
        for nm in names:
            jobs.append(("split", rd, nm, r.extra["lag"], int(g2c["gaussian_center_k"]), int(g2c["aux_seed"]),
                         bool(g2c["require_full_age"])))
            jmeta.append(r)
    log(f"gates: {len(pilots)} pilot runs ({sum(s in TERMINAL_OK for s in states.values())} terminal); "
        f"{nk} K checks + {len(jobs) - nk} checkpoint splits on {workers} workers")
    out = drift.run_pool(_job, jobs, workers, log, "gate checkpoints")
    for row, r in zip(out, jmeta):
        row.update({"key": r.extra["key"], "seed": r.spec.seed, "run_id": r.spec.run_id})
    k_rows, split_rows = out[:nk], out[nk:]
    bs = g2c["bootstrap"]
    S = {}
    for key in sorted({r.extra["key"] for r in pilots}):
        ids = [r.spec.run_id for r in pilots if r.extra["key"] == key]
        if any(states[i] not in TERMINAL_OK for i in ids):
            S[key] = {"state": "pending", "S": float("nan")}
            continue
        p = drift.pooled([x for x in split_rows if x["key"] == key], int(bs["resamples"]), float(bs["lower_quantile"]),
                         int(bs["seed"]))
        S[key] = {**p, "state": "ok" if p["n_checkpoints"] else "no_usable_checkpoints"}
    g2 = {}
    for t in tasks:
        g2[t] = g2_task(M, t, c1[t], g1, S)
        log(f"G2 {t} at c={g2[t]['cap']:g}: S(N)={g2[t]['S_N']} " + "; ".join(
            f"{lv}: S={v.get('S')} LB={v.get('lower_bound')} pass={v.get('pass')}" for lv, v in g2[t]["candidates"].items())
            + f" -> W={g2[t]['W']} ({g2[t]['W_status']})")
    g3 = g3_rows(M, pilots, k_rows, states)
    # every K a Stage 1 cell will look up: from G3, or (no declared pilot) the fallback value, flagged
    for lay in np_["layers"]:
        if not is_continuous(M, lay["task"]):
            continue
        for c, _ in lay["cells"]:
            cap = float(M["methods"]["vtrace"]["pg_rho_bar"]) if lay["algo"] == "vtrace" else \
                (float(c1[lay["task"]]["c1_cap"]) if float(c) == 1.0 else float(c))
            kk = k_key(lay["task"], lay["algo"], int(lay["lag"]), cap)
            if kk not in g3 and c1[lay["task"]]["c1_status"] not in PENDING_C1:
                g3[kk] = {"K": int(g3c["none_pass"]), "flagged": True, "status": "not_planned",
                          "rule": "no N pilot at this (lag, cap, algo): none_pass value, flagged"}
    for kk, v in g3.items():
        log(f"G3 {kk}: K={v.get('K')} ({v['status']})")
    errors = [x for x in out if str(x.get("skip", "")).startswith("error")]
    pending = [f"pilot not terminal: {rid} ({st})" for rid, st in states.items() if st not in TERMINAL_OK]
    pending += [f"{t}: c=1 {c1[t]['c1_status']}" for t in tasks if c1[t]["c1_status"] in PENDING_C1]
    pending += [f"{t}: G2 pending" for t in tasks if g2[t]["W_status"] == "pending"]
    pending += [f"G3 {k} pending" for k, v in g3.items() if v["status"] == "pending"]
    pending += [f"checkpoint error: {x['run_id']}/{x.get('name')}: {x['skip']}" for x in errors]
    pending += [f"pilot config differs from the current plan: {rid}" for rid in cfg_mismatch]
    resolved = {"tasks": {t: {**{k: c1[t][k] for k in ("c1_cap", "c1_status", "c1_exploratory", "fallback_required")},
                              **{k: g2[t][k] for k in ("W", "W_passed", "W_status")}} for t in tasks},
                "g1": {k: {"state": v["state"], "gated": v["gated"]} for k, v in g1.items()},
                "K": {k: {"K": v.get("K"), "flagged": v.get("flagged", False), "status": v["status"]} for k, v in g3.items()}}
    for t in tasks:
        if resolved["tasks"][t]["W"] is None:
            resolved["tasks"][t]["W"] = np_["weak_candidates"][0]
    rows_file = Path(rows_file) if rows_file is not None else results / "pilot" / "gate_checkpoints.json"
    write_json(rows_file, {"G2_split_rows": split_rows, "G3_k_rows": k_rows, "note": "SC-off pilot checkpoints only"})
    gates = {"schema": "np_gates_v1", "design": "DESIGN.md section 4", "computed_unix": time.time(),
             "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "matrix_sha256": sha256_file(roots.matrix), "design_sha256": sha256_file(roots.design),
             "resolutions_sha256": sha256_file(roots.resolutions),
             "pilot_config_hashes": {r.spec.run_id: r.config_hash for r in pilots}, "code_hash_now": followup_code_hash(), "pilot_code_hashes": hashes, "pilot_states": states,
             "fallback_tasks_run": fb_started, "sc_on_runs_read": 0, "complete": not pending, "pending": pending,
             "G1": {"rows": g1, "tasks": c1, "thresholds": {t: thresholds(M, t) for t in tasks}},
             "G2": {"tasks": g2, "S": {k: {kk: vv for kk, vv in v.items() if kk != "seeds"} for k, v in S.items()},
                    "checkpoint_names": names, "rule": g2c},
             "G3": {"rows": g3, "rule": g3c},
             "resolved": resolved,
             "checkpoint_rows_file": str(rows_file), "checkpoint_rows_sha256": sha256_file(rows_file),
             "seeds": seeds_of(M, np_["pilots"]["seeds"])}
    record_extra(results, {"phase": "np_offline", "kind": "gates (frozen-buffer checkpoint analysis)",
                           "train_transitions": 0, "eval_transitions": 0, "wall_seconds": time.time() - t0,
                           "cpu_seconds": sum(os.times()[:4]) - c0})
    return gates
