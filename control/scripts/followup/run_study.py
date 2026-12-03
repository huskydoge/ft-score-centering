#!/usr/bin/env python
"""Follow-up study driver (FOLLOWUP_PROPOSAL.md section 10).

  --phase audit                       pytest (old + follow-up) -> results/followup/audit_tests.json
  --phase oracle                      FrozenLake exact DP mechanism suite + FrozenLake fresh gate (seeds 10-12)
  --phase pilot --stage S             S in throughput | lr | fresh_gate | stress | kcheck  (each checks the previous)
  --phase pilot --stage boundary      exploratory L=16 boundary check (pilot.boundary_check; never confirmatory)
  --phase freeze --scope SCOPE        SCOPE in frozenlake | main: preregistration + run manifest + sha256
  --phase confirm --scope SCOPE       checks frozen hashes and gates, then runs (or --dry-run lists) the block
Every stage keeps run ids stable, so re-invoking resumes instead of re-billing.  Selection rules are those
written in configs/followup/experiment_matrix.yaml before any pilot ran.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from sc_rl.followup.config import CONFIGS, MATRIX, RESULTS, followup_code_hash, load_matrix, load_resolutions  # noqa: E402
from sc_rl.followup.schedule import (apply_budget_override, budget_state, execute, plan_run,  # noqa: E402
                                     record_extra, status, to_execute)
from sc_rl.utils import read_json, read_jsonl, sha256_file, sha256_obj, version_info, write_json  # noqa: E402

PILOT = RESULTS / "pilot"
TASKS = ("lunar", "hopper")


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def auc_of(run_id: str, key: str = "undisc_return", who: str = "learner") -> float:
    """AUC over actual eval steps on [0, N] / N (shared with build_report); NaN if incomplete or short of N."""
    from sc_rl.followup.analysis import auc, curve, load

    r = load(RESULTS / "runs" / run_id)
    if r["status"] != "complete" or r["manifest"] is None:
        return float("nan")
    x, y = curve(r["evals"], key, who)
    return auc(x, y, float(r["manifest"]["config"]["nominal_steps"]))


def final_of(run_id: str, key: str = "undisc_return") -> float:
    d = RESULTS / "runs" / run_id
    if status(RESULTS, run_id) != "complete":
        return float("nan")
    ev = [e for e in read_jsonl(d / "eval.jsonl") if e["tag"] == "final"]
    return float(ev[-1]["learner"][key]) if ev else float("nan")


def metrics_of(run_id: str) -> list[dict]:
    p = RESULTS / "runs" / run_id / "metrics.jsonl"
    return read_jsonl(p) if p.exists() else []


def code_hashes(runs) -> dict:
    out = {}
    for r in runs:
        mf = RESULTS / "runs" / r.spec.run_id / "manifest.json"
        if mf.exists():
            out[r.spec.run_id] = read_json(mf).get("code_hash")
    return out


def same_code(runs, stage: str) -> bool:
    h = code_hashes(runs)
    if len(set(h.values())) > 1:
        log(f"[refuse] {stage}: runs feeding this selection used different training code {sorted(set(h.values()))}; "
            "re-run the stale runs under the current code before selecting")
        return False
    return True


def run_block(runs, M, args, extra=None) -> dict:
    todo, skipped = to_execute(runs, RESULTS, retry_errors=getattr(args, "retry_errors", False),
                               retry_censored=getattr(args, "retry_censored", False))
    for r, why in skipped:
        log(f"[skip] {r.spec.run_id}: {why}")
    if getattr(args, "dry_run", False):
        st = budget_state(M, RESULTS)
        tot = sum(r.nominal for r in todo)
        log(f"[dry-run] {len(todo)} runs to launch, {tot / 1e6:.2f}M nominal train steps, "
            f"{sum(r.expected_eval for r in todo) / 1e6:.2f}M expected eval; budget used so far "
            f"train {st['train_total'] / 1e6:.2f}M eval {st['eval_total'] / 1e6:.2f}M")
        for r in todo:
            log(f"   {r.spec.run_id}  N={r.nominal}  max_batch={r.max_batch}  block={r.budget_block}")
        return {"dry_run": True, "todo": [r.spec.run_id for r in todo]}
    if not todo:
        return {"launched": []}
    return execute(todo, M, RESULTS, CONFIGS, extra, max_jobs=args.max_gpus, log=log)


def write_res(update: dict) -> dict:
    p = CONFIGS / "pilot_resolutions.json"
    cur = read_json(p) if p.exists() else {}
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(cur.get(k), dict):
            for kk, vv in v.items():
                if isinstance(vv, dict) and isinstance(cur[k].get(kk), dict):
                    cur[k][kk].update(vv)
                else:
                    cur[k][kk] = vv
        else:
            cur[k] = v
    write_json(p, cur)
    return cur


def eval_len_estimate(tasks=TASKS) -> dict:
    """Mean evaluation episode length per task from finished follow-up runs (for eval-budget commitments)."""
    out = {}
    for t in tasks:
        L = []
        for d in (RESULTS / "runs").glob(f"fu.*.{t}.*"):
            if (d / "eval.jsonl").exists():
                L += [e["learner"]["mean_length"] for e in read_jsonl(d / "eval.jsonl")]
        if L:
            out[t] = float(np.mean(L))
    return out


# ----------------------------------------------------------------------------
# audit
# ----------------------------------------------------------------------------


def phase_audit(args, M) -> int:
    import os
    import shutil
    import tempfile

    from sc_rl.harness import run_resource_totals

    out = {}
    for name, target in (("old_suite", ["tests", "--ignore=tests/followup"]), ("followup_suite", ["tests/followup"])):
        t0, c0 = time.time(), sum(os.times()[2:4])                    # children user + system CPU
        tmp = Path(tempfile.mkdtemp(prefix=f"sc_{name}_"))
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={tmp}",
                            *target], cwd=ROOT, capture_output=True, text=True,
                           env={**__import__("os").environ, "OMP_NUM_THREADS": "1"})
        tail = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-500:]
        out[name] = {"returncode": p.returncode, "summary": tail, "seconds": time.time() - t0}
        if name == "followup_suite":            # pytest trainers step real environments: meter them as "tests"
            tot = {"train_transitions": 0, "eval_transitions": 0}
            for rd in {f.parent.parent for f in tmp.rglob("resources/session_*.json")}:
                u = run_resource_totals(rd)
                tot["train_transitions"] += int(u["train_transitions"])
                tot["eval_transitions"] += int(u["eval_transitions"])
            out[name]["metered_env_transitions"] = tot
            record_extra(RESULTS, {"phase": "tests", "kind": "pytest tests/followup (final audit)", **tot,
                                   "wall_seconds": time.time() - t0, "cpu_seconds": sum(os.times()[2:4]) - c0})
        shutil.rmtree(tmp, ignore_errors=True)
        (RESULTS / "audit").mkdir(parents=True, exist_ok=True)
        (RESULTS / "audit" / f"pytest_{name}.txt").write_text(p.stdout + "\n" + p.stderr)
        log(f"{name}: {tail}")
    out["audit_document"] = str(RESULTS / "audit_before_followup.md")
    out["audit_document_exists"] = (RESULTS / "audit_before_followup.md").exists()
    out["code_hash"] = followup_code_hash()
    out["versions"] = version_info()
    write_json(RESULTS / "audit_tests.json", out)
    return 0 if all(v["returncode"] == 0 for k, v in out.items() if k.endswith("_suite")) else 1


# ----------------------------------------------------------------------------
# FrozenLake
# ----------------------------------------------------------------------------


def fl_runs(M, block, seeds, baselines, methods, lag, priority=0):
    out = []
    for s in seeds:
        for b in baselines:
            for m in methods:
                out.append(plan_run(M, {}, block, "frozenlake", "frozenlake", m, s, lag, priority,
                                    overrides={"baseline": b}, tag=b))
    return out


def phase_oracle(args, M) -> int:
    from sc_rl.followup import frozenlake as fl

    out_dir = RESULTS / "oracle" / "frozenlake"
    summ = out_dir / "frozenlake_oracle.json"
    if not summ.exists() or args.redo_oracle:
        t0, c0 = time.time(), time.process_time()
        s = fl.oracle_suite(out_dir)
        write_json(summ, s)
        record_extra(RESULTS, {"phase": "frozenlake", "kind": "dp_oracle_mc_checks",
                               "train_transitions": int(s.get("mc_transitions", 0)), "eval_transitions": 0,
                               "wall_seconds": time.time() - t0, "cpu_seconds": time.process_time() - c0})
    s = read_json(summ)
    failed = [k for k, v in s.get("checks", {}).items()
              if v is False or (isinstance(v, dict) and v.get("pass") is False)]
    if not s.get("all_hard_checks_passed"):
        failed = failed or ["all_hard_checks_passed is false"]
    log(f"FrozenLake DP: J*={s.get('J_star')} J0={s.get('J0_uniform')} hard checks failed: {failed or 'none'}")
    if failed:
        log("exact relations failed -> fix the implementation before any FrozenLake training (proposal 10)")
        return 1
    # fresh gate (seeds 10-12, lag 0, both baselines)
    fc = M["frozenlake"]
    runs = fl_runs(M, "fl_gate", M["seeds"]["frozenlake_gate"], fc["baselines"], ["tis"], 0)
    run_block(runs, M, args)
    if args.dry_run:
        return 0
    J_star, J0 = float(s["J_star"]), float(s["J0_uniform"])
    thr = J0 + float(fc["gate"]["frac_of_gap"]) * (J_star - J0)
    gate = {"J_star": J_star, "J0": J0, "threshold": thr, "rule": "exact final success >= threshold on >= 2 of 3",
            "baselines": {}}
    for b in fc["baselines"]:
        rows = [r for r in runs if r.spec.overrides["baseline"] == b]
        finals = {r.spec.seed: final_of(r.spec.run_id, "exact_success") for r in rows}
        npass = sum(1 for v in finals.values() if math.isfinite(v) and v >= thr)
        gate["baselines"][b] = {"final_exact_success": finals, "n_pass": npass,
                                "passed": npass >= int(fc["gate"]["min_seeds"]),
                                "auc": {r.spec.seed: auc_of(r.spec.run_id) for r in rows}}
    write_json(CONFIGS / "frozenlake_gate.json", gate)
    log(f"FrozenLake gate: {json.dumps({b: g['passed'] for b, g in gate['baselines'].items()})} threshold {thr:.3f}")
    return 0


# ----------------------------------------------------------------------------
# pilots
# ----------------------------------------------------------------------------


def stage_throughput(args, M) -> int:
    runs = []
    for task, method, lag in M["pilot"]["throughput"]["configs"]:
        runs.append(plan_run(M, {}, "throughput", "pilot_profile", task, method, 0, lag, 0,
                             nominal=int(M["pilot"]["throughput"]["transitions_per_config"]),
                             overrides={} if method == "ppo" else {"actor_lr": 3.0e-4}))
    t0 = time.time()
    run_block(runs, M, args)
    if args.dry_run:
        return 0
    rows = {}
    for r in runs:
        ms = metrics_of(r.spec.run_id)
        d = RESULTS / "runs" / r.spec.run_id
        if not ms:
            continue
        man = read_json(d / "manifest.json")
        res = [read_json(f) for f in (d / "resources").glob("session_*.json")]
        cal = read_json(d / "calibration.json") if (d / "calibration.json").exists() else {}
        steps = sum(m["batch_transitions"] for m in ms)
        secs = sum(m["round_seconds"] for m in ms)
        col = sum(m["collect_seconds"] for m in ms)
        upd = sum(m["update_seconds"] for m in ms)
        ev = read_jsonl(d / "eval.jsonl")
        ev_s = sum(s["eval_seconds"] for s in res)
        ev_tr = sum(s["eval_transitions"] for s in res)
        rows[r.spec.run_id] = {"task": r.spec.task, "method": r.spec.method, "lag": r.spec.lag,
                               "train_steps_per_sec": steps / secs, "collect_steps_per_sec": steps / col,
                               "update_seconds_per_round": upd / len(ms), "rounds": len(ms),
                               "mean_batch": steps / len(ms), "eval_seconds": ev_s, "eval_transitions": ev_tr,
                               "eval_seconds_per_transition": ev_s / max(ev_tr, 1), "eval_points": len(ev),
                               "calibration_seconds": cal.get("seconds"),
                               "wall_seconds": sum(s["wall_seconds"] for s in res),
                               "cpu_seconds": sum(s["cpu_seconds"] for s in res),
                               "actor_params": man["actor_params"], "critic_params": man["critic_params"],
                               "peak_vram_bytes": max(s["peak_vram_bytes"] for s in res), "device": "cpu"}
    write_json(PILOT / "throughput.json", {"rows": rows, "pilot_wall_seconds": time.time() - t0,
                                           "load_average": list(__import__("os").getloadavg()),
                                           "note": "CPU learners (tiny MLPs); OMP threads 1; 2 concurrent jobs"})
    for k, v in rows.items():
        log(f"{k}: {v['train_steps_per_sec']:.0f} steps/s train, eval {v['eval_seconds_per_transition'] * 1e6:.0f} "
            f"us/transition, update {v['update_seconds_per_round']:.2f}s/round, params {v['actor_params']}/"
            f"{v['critic_params']}")
    return 0


def pilot_block(task: str, default: str) -> str:
    return {"swimmer": "swimmer_fallback", "fetch": "fetch"}.get(task, default)


def lr_runs(M, tasks=TASKS):
    out = []
    pl = M["pilot"]["lr_selection"]
    for task in tasks:
        for algo in pl["algos"]:
            for lr in M["defaults"]["actor_lr_candidates"]:
                for s in M["seeds"][pl["seeds"]]:
                    out.append(plan_run(M, {}, "pilot_lr", pilot_block(task, "pilot_lr"), task, algo, s, 0, 0,
                                        nominal=int(M["tasks"][task]["pilot_steps"]),
                                        overrides={"actor_lr": lr, "eval": M["pilot"]["pilot_eval"]},
                                        tag=f"lr{lr:g}"))
    return out


def stage_lr(args, M) -> int:
    tasks = tuple(args.tasks.split(",")) if args.tasks else TASKS
    runs = lr_runs(M, tasks)
    run_block(runs, M, args)
    if args.dry_run:
        return 0
    if not same_code(runs, "lr pilot"):
        return 3
    sel, res = {}, {}
    for task in tasks:
        for algo in M["pilot"]["lr_selection"]["algos"]:
            table = {}
            for lr in M["defaults"]["actor_lr_candidates"]:
                rs = [r for r in runs if r.spec.task == task and r.spec.method == algo
                      and r.spec.overrides["actor_lr"] == lr]
                a = [auc_of(r.spec.run_id) for r in rs]
                table[lr] = {"auc_by_seed": {r.spec.seed: x for r, x in zip(rs, a)},
                             "mean": float(np.mean(a)), "se": float(np.std(a, ddof=1) / math.sqrt(len(a)))}
            ok = {lr: t for lr, t in table.items() if math.isfinite(t["mean"])}
            if not ok:
                log(f"lr pilot {task}/{algo}: no complete candidate")
                continue
            best = max(ok, key=lambda lr: ok[lr]["mean"])
            ties = [lr for lr, t in ok.items() if t["mean"] >= ok[best]["mean"] - ok[best]["se"]]
            chosen = min(ties)
            sel.setdefault(task, {})[algo] = {"table": {str(k): v for k, v in table.items()}, "best_mean": best,
                                              "ties_within_one_se": ties, "chosen": chosen}
            res.setdefault(task, {})[algo] = chosen
            log(f"lr pilot {task}/{algo}: " + ", ".join(f"{lr:g}: {t['mean']:.1f}+-{t['se']:.1f}"
                                                        for lr, t in table.items()) + f" -> {chosen:g}")
    prev = read_json(PILOT / "lr_selection.json")["selection"] if (PILOT / "lr_selection.json").exists() else {}
    write_json(PILOT / "lr_selection.json", {"rule": M["pilot"]["lr_selection"]["rule"], "selection": {**prev, **sel}})
    write_res({"actor_lr": res})
    return 0


def random_reference(M, task: str) -> dict:
    from sc_rl.followup.config import FURunSpec, resolve_config
    from sc_rl.followup.core import SlotEnvs, random_policy_reference

    p = PILOT / f"random_reference_{task}.json"
    if p.exists():
        return read_json(p)
    spec = FURunSpec("random", "fresh_matched", "fresh_gate", task, "ppo", 0)
    cfg = resolve_config(M, spec)
    n = int(M["pilot"]["fresh_gate"]["random_reference_episodes"])
    seeds = [cfg["final_eval_env_seeds"][0] + int(M["seeds"]["random_policy_seed_offset"]) + i for i in range(n)]
    t0, c0 = time.time(), time.process_time()
    env = SlotEnvs(cfg["env_id"], 1, int(cfg["horizon"]))
    r = random_policy_reference(env, seeds, np.random.default_rng(12345), float(cfg["gamma"]))
    record_extra(RESULTS, {"phase": "fresh_matched", "kind": f"random_reference_{task}", "train_transitions": 0,
                           "eval_transitions": r["transitions"], "wall_seconds": time.time() - t0,
                           "cpu_seconds": time.process_time() - c0})
    write_json(p, r)
    return r


def fresh_runs(M, res, tasks=TASKS):
    out = []
    for s in M["seeds"]["fresh_gate"]:
        for task in tasks:
            for algo in M["pilot"]["fresh_gate"]["algos"]:
                blk = pilot_block(task, "fresh_ppo" if algo == "ppo" else "fresh_matched")
                out.append(plan_run(M, res, "fresh_gate", blk, task, algo, s, 0, 0))
    return out


def stage_fresh(args, M) -> int:
    res = load_resolutions(CONFIGS)
    if not res.get("actor_lr"):
        log("lr pilot not resolved")
        return 2
    tasks = tuple(args.tasks.split(",")) if args.tasks else TASKS
    runs = fresh_runs(M, res, tasks)
    run_block(runs, M, args, extra=None)
    if args.dry_run:
        return 0
    if not same_code(runs, "fresh gate"):
        return 3
    fg = M["pilot"]["fresh_gate"]
    gp = CONFIGS / "fresh_gate.json"
    gate = read_json(gp) if gp.exists() else {"tasks": {}}
    for task in tasks:
        rnd = random_reference(M, task)
        J_r = rnd["undisc_return"]
        by = {algo: [r for r in runs if r.spec.task == task and r.spec.method == algo] for algo in fg["algos"]}
        fin = {a: {r.spec.seed: final_of(r.spec.run_id) for r in rs} for a, rs in by.items()}
        aucs = {a: {r.spec.seed: auc_of(r.spec.run_id) for r in rs} for a, rs in by.items()}
        states = {a: {r.spec.seed: status(RESULTS, r.spec.run_id) for r in rs} for a, rs in by.items()}
        tg = M["tasks"][task]["fresh_gate"]
        ppo_f = [v for v in fin["ppo"].values() if math.isfinite(v)]
        med_ppo = float(np.median(ppo_f)) if ppo_f else float("nan")
        succ = None
        if "success_rate" in tg:
            # FetchReach (FOLLOWUP 10.9): PPO and the matched learner must reach the goal, success rate >= threshold on
            # the 100 final evaluation episodes, on >= min_seeds seeds
            thr = float(tg["success_rate"])
            succ = {a: {r.spec.seed: final_of(r.spec.run_id, "success_rate") for r in rs} for a, rs in by.items()}
            ppo_pass = sum(math.isfinite(v) and v >= thr for v in succ["ppo"].values()) >= int(fg["min_seeds"])
            score, ppo_abs = succ, None
        else:
            ppo_abs = float(tg["ppo_abs"])
            ppo_pass = sum(v >= ppo_abs for v in ppo_f) >= int(fg["min_seeds"])
            thr = J_r + float(fg["rel_frac"]) * (med_ppo - J_r)
            score = fin
        algo_gate = {}
        for a in fg["algos"]:
            if a == "ppo":
                continue
            ok = [s for s, v in score[a].items() if math.isfinite(v) and (v >= thr if succ else v > thr)
                  and states[a][s] == "complete"]
            numfail = [s for s, x in states[a].items() if x == "numerical_failure"]
            algo_gate[a] = {"final": fin[a], "auc": aucs[a], "status": states[a], "n_pass": len(ok),
                            "numerical_failures": numfail,
                            "passed": bool(ppo_pass and len(ok) >= int(fg["min_seeds"]) and not numfail)}
            if succ:
                algo_gate[a]["success_final"] = succ[a]
        ppo_auc = [v for v in aucs["ppo"].values() if math.isfinite(v)]
        delta = 0.05 * (float(np.median(ppo_auc)) - J_r) if ppo_auc else float("nan")
        gate["tasks"][task] = {"J_random": J_r, "J_random_se": rnd["undisc_return_se"], "ppo_final": fin["ppo"],
                               "ppo_auc": aucs["ppo"], "ppo_abs_threshold": ppo_abs, "ppo_passed": bool(ppo_pass),
                               "median_ppo_final": med_ppo, "matched_threshold": thr, "algos": algo_gate,
                               "delta_auc": delta, "delta_rule": "0.05 * (median fresh PPO AUC - random AUC)",
                               "median_ppo_auc": float(np.median(ppo_auc)) if ppo_auc else None}
        if succ:
            gate["tasks"][task].update({"rule": "success_rate", "success_threshold": thr, "ppo_success_final": succ["ppo"],
                                        "J_random_success": rnd.get("success_rate")})
        log(f"fresh gate {task}: J_random {J_r:.1f}, PPO finals {fin['ppo']} pass={ppo_pass}; matched threshold "
            f"{thr:.1f}; " + "; ".join(f"{a}: {g['final']} pass={g['passed']}" for a, g in algo_gate.items())
            + f"; delta {delta:.2f}")
    write_json(gp, gate)
    return 0


def stress_runs(M, res, tasks=TASKS):
    st = M["pilot"]["stress"]
    out = []
    for task in tasks:
        for lag in st["lag_candidates"]:
            for s in M["seeds"][st["seeds"]]:
                out.append(plan_run(M, res, "pilot_stress", pilot_block(task, "pilot_stress"), task, st["method"], s, lag, 0,
                                    nominal=int(M["tasks"][task]["pilot_steps"]),
                                    overrides={"eval": M["pilot"]["pilot_eval"]}))
    return out


def stage_stress(args, M) -> int:
    res = load_resolutions(CONFIGS)
    gate = read_json(CONFIGS / "fresh_gate.json") if (CONFIGS / "fresh_gate.json").exists() else None
    if not gate:
        log("fresh gate missing")
        return 2
    tasks = tuple(args.tasks.split(",")) if args.tasks else TASKS
    runs = stress_runs(M, res, tasks)
    run_block(runs, M, args)
    if args.dry_run:
        return 0
    if not same_code(runs, "stress pilot"):
        return 3
    st, act = M["pilot"]["stress"], M["pilot"]["mechanism_activation"]
    sp = CONFIGS / "stress_gate.json"
    out = read_json(sp) if sp.exists() else {"tasks": {}}
    lags_sel = {}
    for task in tasks:
        rows = {}
        for lag in st["lag_candidates"]:
            full, per_seed = [], {}
            for r in [x for x in runs if x.spec.task == task and x.spec.lag == lag]:
                ms = [m for m in metrics_of(r.spec.run_id) if m["realized_lag"] == lag]
                per_seed[r.spec.seed] = len(ms)
                full += ms
            calibrated = all(n >= int(st["min_full_age_updates"]) for n in per_seed.values()) and len(per_seed) == 2
            med = lambda k: float(np.median([m[k] for m in full])) if full else float("nan")  # noqa: E731
            rows[lag] = {"full_age_updates_by_seed": per_seed, "calibrated": calibrated,
                         "kl_q_p_median": med("kl_q_p_mean"), "kl_q_p_p95_median": med("kl_q_p_p95") if full else None,
                         "tail_mass_median": med("tail_mass"), "clip_fraction_median": med("clip_fraction"),
                         "rel_center_grad_median": med("rel_center_grad"),
                         "rel_center_grad_unbiased_median": med("rel_center_grad_unbiased"),
                         "ess_weight_frac_median": med("ess_weight_frac"),
                         "center_grad_norm_median": med("center_grad_norm"),
                         "ratio_q99_median": float(np.median([m["ratio_quantiles"]["q99"] for m in full])) if full
                         else None, "auc_by_seed": {x.spec.seed: auc_of(x.spec.run_id) for x in runs
                                                    if x.spec.task == task and x.spec.lag == lag}}
        lo, hi = st["kl_window"]
        cand = [lag for lag in st["lag_candidates"] if rows[lag]["calibrated"] and lo <= rows[lag]["kl_q_p_median"] <= hi]
        chosen = min(cand) if cand else None
        active = None
        if chosen is not None:
            r = rows[chosen]
            active = bool(r["tail_mass_median"] >= float(act["min_tail_mass"])
                          and r["rel_center_grad_unbiased_median"] >= float(act["min_rel_correction"]))
        out["tasks"][task] = {"rows": {str(k): v for k, v in rows.items()}, "selected_lag": chosen,
                              "kl_window": [lo, hi], "mechanism_active": active,
                              "activation_thresholds": act, "fresh_gate_tis": gate["tasks"].get(task, {})
                              .get("algos", {}).get("tis_gae", {}).get("passed")}
        lags_sel[task] = chosen
        log(f"stress {task}: " + "; ".join(f"L{k}: cal={v['calibrated']} KL={v['kl_q_p_median']:.4f} "
                                          f"tail={v['tail_mass_median']:.2e} relC={v['rel_center_grad_median']:.3f} "
                                          f"relC_unb={v['rel_center_grad_unbiased_median']:.3f}"
                                          for k, v in rows.items()) + f" -> lag {chosen}, active={active}")
    write_json(sp, out)
    write_res({"lag": lags_sel})
    return 0


def stage_kcheck(args, M) -> int:
    from sc_rl.followup.diagnose import gaussian_k_check

    res = load_resolutions(CONFIGS)
    sg = read_json(CONFIGS / "stress_gate.json")
    rule = M["pilot"]["gaussian_k_rule"]
    out = {"rule": rule, "tasks": {}, "tasks_considered": list(res.get("tasks", TASKS))}
    chosen_k = int(M["defaults"]["aux_k"])
    for task in tuple(res.get("tasks", TASKS)):
        if M["tasks"][task]["action"] != "continuous":
            continue
        lag = sg["tasks"].get(task, {}).get("selected_lag")
        if lag is None:
            out["tasks"][task] = {"skipped": "no selected lag"}
            continue
        rows = []
        for r in stress_runs(M, res, (task,)):
            if r.spec.lag != lag:
                continue
            for name in rule["checkpoint_names"]:
                x = gaussian_k_check(RESULTS / "runs" / r.spec.run_id, name, M, rule["ladder"], int(rule["reference_k"]))
                if x is not None and x["realized_lag"] == lag:           # full-age checkpoints only
                    rows.append(x)
        ladder = {}
        for K in rule["ladder"]:
            vals = [x["ratio"][str(K)] for x in rows]
            ladder[K] = float(np.median(vals)) if vals else float("nan")
        ok = [K for K in rule["ladder"] if ladder[K] < float(rule["ratio_threshold"])]
        k_task = ok[0] if ok else int(rule["ladder"][-1])
        chosen_k = max(chosen_k, k_task)
        status_k = "not_evaluable" if not rows else ("satisfied" if ok else "threshold_not_met")
        out["tasks"][task] = {"lag": lag, "checks": rows, "median_ratio_by_K": ladder, "chosen_K": k_task,
                              "k_rule_satisfied": bool(ok), "k_rule_status": status_k,
                              "n_full_age_checkpoints": len(rows)}
        log(f"K check {task} (lag {lag}): " + ", ".join(f"K={k}: {v:.3f}" for k, v in ladder.items())
            + f" -> K={k_task}")
    out["chosen_K_all_gaussian_sc"] = chosen_k
    write_json(CONFIGS / "gaussian_k_check.json", out)
    write_res({"aux_k": chosen_k})
    return 0


def boundary_runs(M, res):
    """Exploratory L=16 boundary check (pilot.boundary_check): SC branch of an existing SC-off stress pair."""
    bc = M["pilot"]["boundary_check"]
    task, st = bc["task"], M["pilot"]["stress"]
    nominal = int(M["tasks"][task]["pilot_steps"])
    sc = [plan_run(M, res, "pilot_stress", bc["budget_block"], task, bc["method"], s, int(bc["lag"]), 0,
                   nominal=nominal, overrides={"eval": M["pilot"]["pilot_eval"]}, tag="boundary")
          for s in M["seeds"][bc["seeds"]]]
    base = [r for r in stress_runs(M, res, (task,)) if r.spec.lag == int(bc["lag"]) and r.spec.method == st["method"]]
    return sc, base


def stage_boundary(args, M) -> int:
    from sc_rl.followup.config import resolve_config

    res = load_resolutions(CONFIGS)
    if not (CONFIGS / "gaussian_k_check.json").exists():
        log("K check missing")
        return 2
    sc, base = boundary_runs(M, res)
    run_block(sc, M, args)
    if args.dry_run:
        return 0
    if not same_code(sc + base, "boundary check"):
        return 3
    bc = M["pilot"]["boundary_check"]
    rows = {}
    for r in sc:
        b = next(x for x in base if x.spec.seed == r.spec.seed)
        ca = read_json(RESULTS / "runs" / b.spec.run_id / "manifest.json")["config"]
        cb = resolve_config(M, r.spec, res)
        diff = sorted(k for k in set(ca) | set(cb) if ca.get(k) != cb.get(k))
        summ = {}
        for rid in (b.spec.run_id, r.spec.run_id):
            ms = [m for m in metrics_of(rid) if m["realized_lag"] == r.spec.lag]
            med = lambda k: float(np.median([m[k] for m in ms])) if ms else float("nan")  # noqa: E731
            summ[rid] = {"auc": auc_of(rid), "status": status(RESULTS, rid), "full_age_updates": len(ms),
                         **{k: med(k) for k in ("kl_q_p_mean", "tail_mass", "rel_center_grad",
                                                "rel_center_grad_unbiased", "grad_clip_scale", "step_kl")
                            if ms and k in ms[0]}}
        rows[r.spec.seed] = {"sc_off": b.spec.run_id, "sc_on": r.spec.run_id, "config_keys_differing": diff,
                             "runs": summ, "auc_diff_sc_minus_off": summ[r.spec.run_id]["auc"]
                             - summ[b.spec.run_id]["auc"]}
        log(f"boundary s{r.spec.seed}: AUC off {summ[b.spec.run_id]['auc']:.1f} on {summ[r.spec.run_id]['auc']:.1f} "
            f"(diff {rows[r.spec.seed]['auc_diff_sc_minus_off']:+.1f}); config keys differing {diff}")
    write_json(PILOT / "boundary_check.json", {"declaration": bc, "rows": rows,
                                               "note": "exploratory; 2 seeds at pilot length; never confirmatory"})
    return 0


# ----------------------------------------------------------------------------
# freeze / confirm
# ----------------------------------------------------------------------------


def frozenlake_confirm_runs(M):
    g = read_json(CONFIGS / "frozenlake_gate.json")
    fc = M["frozenlake"]
    ok = [b for b in fc["baselines"] if g["baselines"][b]["passed"]]
    runs = fl_runs(M, "fl_fresh", M["seeds"]["frozenlake10"], ok, ["tis"], 0, priority=1)
    runs += fl_runs(M, "fl_stale", M["seeds"]["frozenlake10"], ok, ["tis", "tis_sc"], int(fc["stale_lag"]), priority=0)
    blocked = [b for b in fc["baselines"] if b not in ok]
    return sorted(runs, key=lambda r: (r.priority, r.spec.seed)), blocked


def main_confirm_runs(M, res, ignore_activation=False):
    fg = read_json(CONFIGS / "fresh_gate.json")
    sg = read_json(CONFIGS / "stress_gate.json")
    runs, blocked = [], {}
    tasks = res.get("tasks", list(TASKS))
    for blk in M["phases"]["confirm_blocks"]:
        base = blk["methods"][0]
        for s in M["seeds"][blk["seeds"]]:
            for task in [t for t in tasks if t in blk.get("tasks", tasks)]:
                tg = fg["tasks"].get(task, {})
                sgt = sg["tasks"].get(task, {})
                why = None
                if not tg.get("algos", {}).get(base, {}).get("passed"):
                    why = f"fresh gate failed for {base}"
                elif sgt.get("selected_lag") is None:
                    why = "no lag reached the pre-registered KL window"
                elif base == "tis_gae" and not sgt.get("mechanism_active") and not ignore_activation:
                    why = "TIS SC mean mechanism not activated at the selected lag (pre-registered activation rule)"
                if why:
                    blocked[f"{blk['name']}/{task}"] = why
                    continue
                for m in blk["methods"]:
                    runs.append(plan_run(M, res, blk["name"], blk["name"], task, m, s, int(sgt["selected_lag"]),
                                         int(blk["priority"]), eval_len=res.get("eval_len")))
    runs.sort(key=lambda r: (r.priority, M["seeds"]["main10"].index(r.spec.seed), r.spec.task))
    return runs, blocked


# Supplementary tasks (FetchReach-v4, Swimmer-v5) at the user's request of 2026-11-02.  Everything lives in its own
# configs directory (configs/followup/supp: matrix copy + additions, gate files, resolutions, freeze), so no file of
# the original freeze changes.  Run with --configs-dir configs/followup/supp --tasks swimmer,fetch.
def phase_freeze_supp(args, M) -> int:
    res = load_resolutions(CONFIGS)
    need = ["fresh_gate.json", "stress_gate.json", "pilot_resolutions.json"]
    missing = [n for n in need if not (CONFIGS / n).exists()]
    if missing:
        log(f"cannot freeze supp: missing {missing}")
        return 2
    tasks = tuple(res["tasks"])
    if any((CONFIGS / n).exists() for n in SUPP):
        log("supp already frozen; refusing")
        return 2
    pilot_hashes = code_hashes(lr_runs(M, tasks) + fresh_runs(M, res, tasks) + stress_runs(M, res, tasks))
    if set(pilot_hashes.values()) != {followup_code_hash()}:
        log(f"cannot freeze supp: pilot runs used code {sorted(set(pilot_hashes.values()))}, current {followup_code_hash()}")
        return 2
    k = read_json(ROOT / "configs" / "followup" / "gaussian_k_check.json")["chosen_K_all_gaussian_sc"]
    res["eval_len"] = eval_len_estimate(tasks)
    res["aux_k"] = int(k)
    # the activation rule is evaluated and reported but does not block (declared in the supp matrix)
    runs, blocked = main_confirm_runs(M, res, ignore_activation=True)
    started = [r.spec.run_id for r in runs if status(RESULTS, r.spec.run_id) is not None]
    if started:
        log(f"refusing to freeze supp: {len(started)} of its runs already started, e.g. {started[:2]}")
        return 2
    write_res({"eval_len": res["eval_len"], "aux_k": res["aux_k"]})
    pre = {"scope": "supp", "matrix_file": str(MATRIX.relative_to(ROOT)), "matrix_sha256": sha256_file(MATRIX),
           "code_hash": followup_code_hash(), "versions": version_info(), "frozen_unix": time.time(),
           "resolutions": res, "pilot_files": {n: sha256_file(CONFIGS / n) for n in need},
           "fresh_gate": read_json(CONFIGS / "fresh_gate.json"), "stress_gate": read_json(CONFIGS / "stress_gate.json"),
           "pilot_run_code_hashes": pilot_hashes, "blocked_blocks": blocked, "declaration": M["supplementary"],
           "endpoints": M["supplementary"]["endpoints"], "analysis": M["analysis"], "budget": M["budget"],
           "budget_used_at_freeze": budget_state(M, RESULTS)}
    man = {"scope": "supp", "n_runs": len(runs), "runs": [r.to_dict() for r in runs],
           "nominal_total": sum(r.nominal for r in runs), "max_overshoot_total": sum(r.max_batch for r in runs)}
    pre["run_manifest_sha256_of_content"] = sha256_obj(man)
    for name, obj in zip(SUPP, (pre, man)):
        f = CONFIGS / name
        write_json(f, obj)
        f.with_suffix(".sha256").write_text(f"{sha256_file(f)}  {f.name}\n")
    log(f"frozen supp: {len(runs)} runs, {man['nominal_total'] / 1e6:.1f}M nominal; blocked {blocked}")
    return 0


SUPP = ("preregistration_supp.json", "run_manifest_supp.json")


def phase_freeze(args, M) -> int:
    scope = args.scope
    res = load_resolutions(CONFIGS)
    common = {"matrix_file": str(MATRIX.relative_to(ROOT)), "matrix_sha256": sha256_file(MATRIX),
              "code_hash": followup_code_hash(), "versions": version_info(), "frozen_unix": time.time()}
    if scope == "frozenlake":
        runs, blocked = frozenlake_confirm_runs(M)
        pre = {**common, "scope": "frozenlake", "gate": read_json(CONFIGS / "frozenlake_gate.json"),
               "dp_summary_sha256": sha256_file(RESULTS / "oracle" / "frozenlake" / "frozenlake_oracle.json"),
               "blocked_baselines": blocked, "seeds": M["seeds"]["frozenlake10"],
               "endpoints": {"primary": "exact success-probability AUC over env steps / N (gamma = 1, so discounted "
                                        "and undiscounted coincide)", "paired_contrast": "tis_sc - tis at lag 16, "
                                        "per baseline", "secondary": "final exact success; fresh vs stale"},
               "analysis": M["analysis"], "frozenlake_config": M["frozenlake"]}
        names = ("preregistration_frozenlake.json", "run_manifest_frozenlake.json")
    else:
        need = ["fresh_gate.json", "stress_gate.json", "pilot_resolutions.json"]
        if any(M["tasks"][t]["action"] == "continuous" for t in TASKS):
            need.append("gaussian_k_check.json")
        missing = [n for n in need if not (CONFIGS / n).exists()]
        if missing:
            log(f"cannot freeze: missing {missing}")
            return 2
        if not args.force_refreeze and any((CONFIGS / n).exists() for n in ("preregistration.json", "run_manifest.json")):
            log("main scope already frozen; refusing (use --force-refreeze only before any confirm run)")
            return 2
        res["eval_len"] = eval_len_estimate()
        write_res({"eval_len": res["eval_len"]})
        runs, blocked = main_confirm_runs(M, res)
        pre = {**common, "scope": "main", "resolutions": res,
               "pilot_files": {n: sha256_file(CONFIGS / n) for n in need},
               "fresh_gate": read_json(CONFIGS / "fresh_gate.json"), "stress_gate": read_json(CONFIGS / "stress_gate.json"),
               "gaussian_k_rule_outcome": {t: {k: v for k, v in x.items() if k != "checks"} for t, x in
                                           (read_json(CONFIGS / "gaussian_k_check.json")["tasks"].items()
                                            if (CONFIGS / "gaussian_k_check.json").exists() else [])},
               "pilot_run_code_hashes": code_hashes(lr_runs(M) + fresh_runs(M, res, tuple(res.get("tasks", TASKS)))
                                                    + stress_runs(M, res, tuple(res.get("tasks", TASKS)))),
               "blocked_blocks": blocked, "seeds": {k: M["seeds"][k] for k in ("main10", "vtrace5")},
               "endpoints": {"primary": "undiscounted stochastic-policy eval-return AUC over env steps / N",
                             "primary_contrast": "tis_gae_sc - tis_gae, 10 paired seeds per task; t CI95, bootstrap, "
                                                 "exact sign-flip with Holm over the two tasks",
                             "secondary": M["analysis"]["secondary_metrics"],
                             "exploratory": "vtrace_sc - vtrace, 5 paired seeds (no p<.05 claims)",
                             "delta": {t: read_json(CONFIGS / "fresh_gate.json")["tasks"].get(t, {}).get("delta_auc")
                                       for t in TASKS}},
               "analysis": M["analysis"], "budget": M["budget"], "budget_used_at_freeze": budget_state(M, RESULTS)}
        names = ("preregistration.json", "run_manifest.json")
    man = {"scope": scope, "n_runs": len(runs), "runs": [r.to_dict() for r in runs],
           "nominal_total": sum(r.nominal for r in runs), "max_overshoot_total": sum(r.max_batch for r in runs)}
    pre["run_manifest_sha256_of_content"] = sha256_obj(man)
    started = [r.spec.run_id for r in runs if status(RESULTS, r.spec.run_id) is not None]
    if started:
        log(f"refusing to (re)freeze: {len(started)} manifest runs already started, e.g. {started[:2]}")
        return 2
    for name, obj in zip(names, (pre, man)):
        f = CONFIGS / name
        if f.exists() and not args.force_refreeze:
            log(f"{f} already frozen; refusing to overwrite (use --force-refreeze only before any confirm run)")
            return 2
        write_json(f, obj)
        f.with_suffix(".sha256").write_text(f"{sha256_file(f)}  {f.name}\n")
    log(f"frozen {scope}: {len(runs)} runs, {man['nominal_total'] / 1e6:.1f}M nominal; blocked {blocked}")
    return 0


# The user's instruction of 2026-11-02 ("没跑的跑完", given after the report listed the blocked and unrun items) runs
# what the pre-registered rules blocked.  Nothing frozen is rewritten: the rule outcomes stay recorded and reported, the
# runs keep the frozen lags / seeds / configs / endpoints, and the addendum is frozen before any of its runs starts.
ADDENDUM = ("addendum_user_unblock.json", "run_manifest_addendum.json")
USER_INSTRUCTION = {"date": "2026-11-02", "text": "没跑的跑完",
                    "context": "reply to the follow-up report, which listed the TIS main block (blocked by the activation "
                               "rule), the FrozenLake fresh/stale matrix (gate failed), FetchReach (optional) and the "
                               "Swimmer fallback (not triggered) as not run, and asked whether to open a new phase"}


def addendum_runs(M, res):
    main, blocked = main_confirm_runs(M, res, ignore_activation=True)
    main = [r for r in main if r.spec.block == "main"]
    fc = M["frozenlake"]
    seeds = M["seeds"]["frozenlake10"]
    fl = fl_runs(M, "fl_stale", seeds, fc["baselines"], ["tis", "tis_sc"], int(fc["stale_lag"]), priority=0)
    fl += fl_runs(M, "fl_fresh", seeds, fc["baselines"], ["tis"], 0, priority=1)
    return main + fl, blocked


def phase_freeze_addendum(args, M) -> int:
    errs = check_frozen(("preregistration.json", "run_manifest.json"))
    if errs:
        log(f"cannot freeze the addendum: {errs}")
        return 2
    pre0, man0 = read_json(CONFIGS / "preregistration.json"), read_json(CONFIGS / "run_manifest.json")
    res = load_resolutions(CONFIGS)
    if res.get("eval_len") != pre0["resolutions"].get("eval_len"):
        log("cannot freeze the addendum: eval_len resolution differs from the frozen one")
        return 2
    # the planner must reproduce the frozen manifest exactly, so the unblocked runs are the ones the freeze would have made
    again, _ = main_confirm_runs(M, res)
    if [r.to_dict() for r in again] != man0["runs"]:
        log("cannot freeze the addendum: re-planning the frozen manifest does not reproduce it")
        return 2
    runs, still_blocked = addendum_runs(M, res)
    g = read_json(CONFIGS / "frozenlake_gate.json")
    pre = {"scope": "addendum", "user_instruction": USER_INSTRUCTION, "frozen_unix": time.time(),
           "matrix_file": str(MATRIX.relative_to(ROOT)), "matrix_sha256": sha256_file(MATRIX),
           "code_hash": followup_code_hash(), "versions": version_info(),
           "base_preregistration_sha256": sha256_file(CONFIGS / "preregistration.json"),
           "pilot_files": pre0["pilot_files"],
           "overrides": {
               "main": {"rule_outcome_kept": pre0["blocked_blocks"],
                        "action": "run the TIS+GAE +/- SC block at the frozen selected lags, seeds main10, frozen "
                                  "resolutions and endpoints, exactly as main_confirm_runs would have planned it",
                        "label": "confirmatory design run after a user override of the activation block. The decision "
                                 "to run followed the SC-off mechanism trends and the exploratory Hopper L16 boundary "
                                 "result, not any SC result at the selected lags; reported with that caveat"},
               "frozenlake": {"rule_outcome_kept": {b: g["baselines"][b]["passed"] for b in M["frozenlake"]["baselines"]},
                              "action": "run fl_stale (tis vs tis_sc, lag 16) and fl_fresh (tis, lag 0) for both "
                                        "baselines, seeds frozenlake10, unchanged config (no retuning)",
                              "label": "exploratory: the learner did not pass the learnability gate"}},
           "endpoints": {"main": pre0["endpoints"],
                         "frozenlake": {"primary": "exact success-probability AUC over env steps / N",
                                        "paired_contrast": "tis_sc - tis at lag 16, per baseline",
                                        "secondary": "final exact success; fresh vs stale"}},
           "analysis": M["analysis"],
           "budget": {"caps": M["budget"], "used_at_addendum_freeze": budget_state(M, RESULTS),
                      "note": "no cap or block allocation changed; the executor censors whatever does not fit"},
           "not_in_this_addendum": {
               "swimmer_fallback": "pre-declared substitute used only if Hopper failed its fresh gate; Hopper passed",
               "fetch_reach": "FOLLOWUP 10.9: considered only after the main work, if the remaining budget covers it"},
           "still_blocked": still_blocked}
    man = {"scope": "addendum", "n_runs": len(runs), "runs": [r.to_dict() for r in runs],
           "nominal_total": sum(r.nominal for r in runs), "max_overshoot_total": sum(r.max_batch for r in runs)}
    pre["run_manifest_sha256_of_content"] = sha256_obj(man)
    started = [r.spec.run_id for r in runs if status(RESULTS, r.spec.run_id) is not None]
    if started:
        log(f"refusing to freeze the addendum: {len(started)} of its runs already started, e.g. {started[:2]}")
        return 2
    for name, obj in zip(ADDENDUM, (pre, man)):
        f = CONFIGS / name
        if f.exists():
            log(f"{f} already frozen; refusing to overwrite")
            return 2
        write_json(f, obj)
        f.with_suffix(".sha256").write_text(f"{sha256_file(f)}  {f.name}\n")
    log(f"frozen addendum: {len(runs)} runs, {man['nominal_total'] / 1e6:.1f}M nominal")
    return 0


def check_frozen(names) -> list[str]:
    errs = []
    for n in names:
        f = CONFIGS / n
        h = f.with_suffix(".sha256")
        if not f.exists() or not h.exists() or h.read_text().split()[0] != sha256_file(f):
            errs.append(f"{n}: missing or hash mismatch")
    return errs


def phase_confirm(args, M) -> int:
    if args.scope == "frozenlake":
        names = ("preregistration_frozenlake.json", "run_manifest_frozenlake.json")
    elif args.scope == "addendum":
        names = ADDENDUM
    elif args.scope == "supp":
        names = SUPP
    else:
        names = ("preregistration.json", "run_manifest.json")
    errs = check_frozen(names)
    if args.scope == "addendum":
        errs += check_frozen(("preregistration.json", "run_manifest.json"))
        if not errs and read_json(CONFIGS / names[0])["base_preregistration_sha256"] != sha256_file(CONFIGS / "preregistration.json"):
            errs.append("preregistration.json changed since the addendum freeze")
    pre = read_json(CONFIGS / names[0]) if not errs else {}
    if pre and pre["matrix_sha256"] != sha256_file(MATRIX):
        errs.append("experiment_matrix.yaml changed since freeze")
    if pre and args.scope in ("main", "addendum", "supp"):
        for n, h in pre["pilot_files"].items():
            if sha256_file(CONFIGS / n) != h:
                errs.append(f"{n} changed since freeze")
    if pre and pre["code_hash"] != followup_code_hash():
        errs.append(f"training code changed since freeze ({pre['code_hash']} -> {followup_code_hash()})")
    if errs:
        for e in errs:
            log(f"[refuse] {e}")
        return 2
    man = read_json(CONFIGS / names[1])
    if sha256_obj(man) != pre["run_manifest_sha256_of_content"]:
        log("[refuse] run manifest content does not match the preregistration")
        return 2
    from sc_rl.followup.config import FURunSpec
    from sc_rl.followup.schedule import Planned

    runs = [Planned(FURunSpec(**r["spec"]), r["budget_block"], r["priority"], r["nominal_steps"], r["max_batch"],
                    r["expected_eval_transitions"], r["config_hash"]) for r in man["runs"]]
    if args.blocks:
        keep = set(args.blocks.split(","))
        runs = [r for r in runs if r.spec.block in keep]
    log(f"confirm {args.scope}: {len(runs)} frozen runs; blocked at freeze: "
        f"{pre.get('blocked_blocks', pre.get('blocked_baselines'))}")
    out = run_block(runs, M, args, extra={"frozen_manifest": names[1], "preregistration_sha256": sha256_file(CONFIGS / names[0])})
    log(json.dumps({k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in out.items()}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", required=True, choices=["audit", "oracle", "pilot", "freeze", "confirm"])
    ap.add_argument("--stage", default=None, choices=[None, "throughput", "lr", "fresh_gate", "stress", "kcheck",
                                                          "boundary"])
    ap.add_argument("--scope", default="main", choices=["main", "frozenlake", "addendum", "supp"])
    ap.add_argument("--max-gpus", type=int, default=2, help="max concurrent jobs (CPU learners; <= 2)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--retry-errors", action="store_true")
    ap.add_argument("--retry-censored", action="store_true", help="launch budget-censored runs that never started "
                    "(after the user's budget override of 2026-11-02)")
    ap.add_argument("--configs-dir", default=None, help="alternative configs directory (configs/followup/supp)")
    ap.add_argument("--blocks", default=None)
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--redo-oracle", action="store_true")
    ap.add_argument("--force-refreeze", action="store_true")
    args = ap.parse_args()
    if args.max_gpus > 2:
        print("refusing: at most two concurrent jobs")
        return 2
    global CONFIGS, MATRIX
    if args.configs_dir:
        CONFIGS = (ROOT / args.configs_dir).resolve()
        MATRIX = CONFIGS / "experiment_matrix.yaml"
    M = apply_budget_override(load_matrix(MATRIX))
    if args.configs_dir:
        if args.phase in ("audit", "oracle") or args.stage in ("throughput", "kcheck", "boundary") \
                or (args.phase == "pilot" and not args.stage):
            log("refusing: only the lr / fresh_gate / stress stages, freeze and confirm run under a supp configs dir")
            return 2
        args.tasks = args.tasks or ",".join(load_resolutions(CONFIGS)["tasks"])
    if "override" in M["budget"]:
        log(f"budget caps raised by the user's instruction of {M['budget']['override']['date']}: train "
            f"{M['budget']['train_transitions'] / 1e6:.0f}M, eval {M['budget']['eval_transitions'] / 1e6:.0f}M")
    RESULTS.mkdir(parents=True, exist_ok=True)
    PILOT.mkdir(parents=True, exist_ok=True)
    if args.phase == "audit":
        return phase_audit(args, M)
    if args.phase == "oracle":
        return phase_oracle(args, M)
    if args.phase == "pilot":
        stages = {"throughput": stage_throughput, "lr": stage_lr, "fresh_gate": stage_fresh, "stress": stage_stress,
                  "kcheck": stage_kcheck, "boundary": stage_boundary}   # boundary: explicit only (exploratory)
        if args.stage is None:
            for name in ("throughput", "lr", "fresh_gate", "stress", "kcheck"):
                rc = stages[name](args, M)
                if rc:
                    return rc
            return 0
        return stages[args.stage](args, M)
    if args.phase == "freeze":
        if args.scope == "supp":
            return phase_freeze_supp(args, M)
        return phase_freeze_addendum(args, M) if args.scope == "addendum" else phase_freeze(args, M)
    return phase_confirm(args, M)


if __name__ == "__main__":
    sys.exit(main())
