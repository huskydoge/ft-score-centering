#!/usr/bin/env python
"""Pilot: throughput, learning gates, unified config selection, lag gate, freeze.

Stages (idempotent; completed runs are reused, never re-billed):
  throughput  short runs per task x trainer x device (cpu, and cuda on --gpus) -> pilot_throughput.json
  heuristics  QueueSwitch random / round-robin / hysteresis on 128 paired gate seeds; Reacher random
  lr          fresh PG on pilot seeds over the actor-lr grid (same grid for every task) + fresh PPO/V-trace
  lag         TIS at the selected lr with L in high_candidates (smallest passing the KL gate)
  freeze      pilot_resolutions.json, pilot_gate.json, anchors, pilot_report.md, resource_forecast.json,
              preregistration.json + run_manifest.json (+ .sha256)
Pilot seeds (0,1,2) are never used for confirmatory runs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sc_rl.analysis import load_run, run_summary  # noqa: E402
from sc_rl.config import apply_resolutions, load_plan, plan_hash, resolutions_path  # noqa: E402
from sc_rl.harness import RunSpec, auc_endpoint, make_run_id, resolve_run_config  # noqa: E402
from sc_rl.scheduler import (PlannedRun, execute, expected_eval_transitions, forecast, ledger,  # noqa: E402
                             plan_phase_runs, record_extra_session, run_status)
from sc_rl.utils import read_json, sha256_file, sha256_obj, version_info, write_json  # noqa: E402

CORE_TASKS = ("queue_switch", "reacher")
LR_GRID = (3.0e-4, 1.0e-3, 3.0e-3)
# Grid note: the plan default 3e-4 is included; the grid extends upward because a dev probe
# (results/dev, pilot seed 0 only) showed that with one actor update per batch 3e-4 barely moves
# the policy within 0.5M steps.  The same grid and rule apply to every task.
THROUGHPUT_ROUNDS = 40


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def pilot_run(plan, stage, task, method, seed, lag=0, lr=None, nominal=None, device="cpu", tag=None,
              phase="pilot") -> PlannedRun:
    overrides = {"actor_lr": lr} if lr is not None else {}
    tag = tag if tag is not None else (f"lr{lr:g}" if lr is not None else "")
    rid = make_run_id(phase, stage, task, method, seed, lag, None, tag)
    spec = RunSpec(run_id=rid, phase=phase, block=stage, task=task, method=method, seed=seed, lag=lag,
                   overrides=overrides, nominal_steps=nominal, device=device)
    cfg = resolve_run_config(plan, spec)
    nom = (int(cfg["nominal_steps"]) if plan["tasks"][task].get("variable_length")
           else int(cfg["rounds"]) * int(cfg["batch_transitions_max"]))
    trainer = plan["methods"][method]["trainer"]
    return PlannedRun(spec=spec, priority=0, order=(0,), nominal_steps=nom, trainer=trainer,
                      config_hash=sha256_obj(cfg),
                      expected_eval_transitions=expected_eval_transitions(plan, task, nom, lag > 0),
                      auc_endpoint=int(cfg["auc_endpoint"]))


def run_batch(args, plan, runs: list[PlannedRun], device: str, phase: str = "pilot") -> None:
    res = Path(args.results)
    todo = [r for r in runs if run_status(res, r.spec.run_id) not in ("complete", "numerical_failure")]
    if not todo:
        return
    slots = args.gpus.split(",") if device == "cuda" else ["cpu0", "cpu1"]
    log(f"launching {len(todo)} pilot runs on {device} slots={slots}")
    execute(todo, slots, args.config, res, args.configs_dir, device, plan, phase,
            extra_manifest={"pilot": True}, log=log)


def summaries(args, runs):
    out = {}
    for r in runs:
        run = load_run(Path(args.results) / "runs" / r.spec.run_id)
        cfg = run["manifest"]["config"] if run["manifest"] else None
        endpoint = cfg["auc_endpoint"] if cfg else float("nan")
        out[r.spec.run_id] = {**run_summary(run, endpoint), "run": run, "spec": r.spec}
    return out


# ----------------------------------------------------------------------------
# throughput
# ----------------------------------------------------------------------------


def stage_throughput(args, plan) -> dict:
    devices = ["cpu"] + (["cuda"] if args.gpus else [])
    measures = {}
    t0 = time.time()
    for device in devices:
        runs = []
        for task in CORE_TASKS:
            t = plan["tasks"][task]
            nominal = THROUGHPUT_ROUNDS * t["episodes_per_batch"] * t["horizon"]
            for method, lag in (("tis_sc", 4), ("ppo", 0), ("vtrace", 4)):
                runs.append(pilot_run(plan, f"throughput_{device}", task, method, 0, lag=lag, nominal=nominal,
                                      device="cuda:0" if device == "cuda" else "cpu", tag=device))
        run_batch(args, plan, runs, device)
        for r in runs:
            d = Path(args.results) / "runs" / r.spec.run_id
            ms = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines()]
            evs = [json.loads(x) for x in (d / "eval.jsonl").read_text().splitlines()]
            sess = [read_json(p) for p in (d / "resources").glob("session_*.json")]
            train_s = sum(m["round_seconds"] for m in ms)
            steps = sum(m["batch_transitions"] for m in ms)
            ev_s = sum(s["eval_seconds"] for s in sess)
            wall = sum(s["wall_seconds"] for s in sess)
            t = plan["tasks"][r.spec.task]
            blocks = sum(1 for e in evs if e["tag"] != "final_precision") * (2 if "sampler" in evs[0] else 1) \
                + t["eval"]["final_episodes"] / t["eval"]["episodes"]
            per_block = ev_s / blocks
            key = f"{r.spec.task}/{r.trainer}/{device}"
            measures[key] = {
                "train_steps_per_sec": steps / train_s, "eval_seconds_per_point": per_block * (2 if r.spec.lag else 1),
                "final_eval_seconds": per_block * t["eval"]["final_episodes"] / t["eval"]["episodes"],
                "checkpoint_seconds": max(0.0, wall - train_s - ev_s), "wall_seconds": wall,
                "cpu_seconds": sum(s["cpu_seconds"] for s in sess),
                "peak_vram_bytes": max(s["peak_vram_bytes"] for s in sess), "rounds": len(ms),
                "measured_with_concurrent_workers": 2}
    # learner device: the faster for the matched MC trainer summed over the core matrix
    core_time = {}
    for device in devices:
        tot = 0.0
        for task in CORE_TASKS:
            m = measures.get(f"{task}/mc/{device}")
            tot += 0.5e6 / m["train_steps_per_sec"] if m else math.inf
        core_time[device] = tot
    chosen = min(core_time, key=core_time.get)
    if "cuda" in core_time and core_time["cuda"] > 0.9 * core_time["cpu"]:
        chosen = "cpu"  # CPU is bitwise reproducible; prefer it unless GPU is clearly (>10%) faster
    out = {"throughput": measures, "core_mc_seconds_per_0.5M": core_time, "learner_device": chosen,
           "pilot_wall_seconds": time.time() - t0, "versions": version_info()}
    write_json(Path(args.results) / "pilot" / "throughput.json", out)
    log(f"throughput: device={chosen} core_time={core_time}")
    return out


# ----------------------------------------------------------------------------
# heuristics
# ----------------------------------------------------------------------------


def stage_heuristics(args, plan) -> dict:
    from sc_rl.envs import make_batch_env
    from sc_rl.envs.queue_switch import heuristic_hysteresis, heuristic_random, heuristic_round_robin

    out = {}
    t0, c0 = time.time(), time.process_time()
    transitions = 0
    base = int(plan["seeds"]["gate_env_seed_base"])
    qs = plan["tasks"]["queue_switch"]
    n = int(plan["pilot"]["learning_gate"]["queue_switch"]["gate_episodes"])
    res_q = {}
    for name in ("random", "round_robin", "hysteresis"):
        env = make_batch_env(qs, n)
        env.reset([base + i for i in range(n)])
        rng = np.random.default_rng(base)
        G, U = np.zeros(n), np.zeros(n)
        for t in range(env.horizon):
            if name == "random":
                a = heuristic_random(env, rng)
            elif name == "round_robin":
                a = heuristic_round_robin(env)
            else:
                a = heuristic_hysteresis(env)
            _, r, *_ = env.step(a)
            G += qs["gamma"] ** t * r
            U += r
            transitions += n
        res_q[name] = {"disc": G.tolist(), "disc_mean": float(G.mean()), "disc_se": float(G.std() / math.sqrt(n)),
                       "undisc_mean": float(U.mean())}
    diff = np.array(res_q["hysteresis"]["disc"]) - np.array(res_q["random"]["disc"])
    g = plan["pilot"]["learning_gate"]["queue_switch"]
    j_rand = res_q["random"]["disc_mean"]
    res_q["gate"] = {"paired_improvement_mean": float(diff.mean()),
                     "paired_improvement_se": float(diff.std(ddof=1) / math.sqrt(n)),
                     "required": g["heuristic_vs_random_frac"] * abs(j_rand),
                     "passed": bool(diff.mean() >= g["heuristic_vs_random_frac"] * abs(j_rand))}
    out["queue_switch"] = res_q
    # Reacher: uniform random actions over the action box, discounted return
    rc = plan["tasks"]["reacher"]
    n_r = int(plan["pilot"]["learning_gate"]["reacher"]["eval_episodes"])
    env = make_batch_env(rc, n_r)
    env.reset([base + 50_000 + i for i in range(n_r)])
    rng = np.random.default_rng(base + 1)
    G, U = np.zeros(n_r), np.zeros(n_r)
    for t in range(env.horizon):
        a = rng.uniform(env.action_low, env.action_high, size=(n_r, env.act_dim))
        _, r, *_ = env.step(a)
        G += rc["gamma"] ** t * r
        U += r
        transitions += n_r
    out["reacher"] = {"random": {"disc_mean": float(G.mean()), "disc_se": float(G.std() / math.sqrt(n_r)),
                                 "undisc_mean": float(U.mean())}}
    record_extra_session(args.results, {"phase": "pilot", "what": "heuristic_gate", "wall_seconds": time.time() - t0,
                                        "cpu_seconds": time.process_time() - c0, "eval_transitions": transitions,
                                        "train_transitions": 0, "gpu_reserved_seconds": 0.0})
    write_json(Path(args.results) / "pilot" / "heuristics.json", out)
    log(f"heuristics: QS random={j_rand:.3f} hysteresis={res_q['hysteresis']['disc_mean']:.3f} "
        f"rr={res_q['round_robin']['disc_mean']:.3f} gate={res_q['gate']['passed']}; "
        f"Reacher random={out['reacher']['random']['disc_mean']:.3f}")
    return out


def gate_threshold(plan, heur, task) -> float:
    if task == "queue_switch":
        jr = heur["queue_switch"]["random"]["disc_mean"]
        jh = heur["queue_switch"]["hysteresis"]["disc_mean"]
        return jr + plan["pilot"]["learning_gate"]["queue_switch"]["learner_gap_frac"] * (jh - jr)
    jr = heur["reacher"]["random"]["disc_mean"]
    return jr + plan["pilot"]["learning_gate"]["reacher"]["random_improvement_frac"] * abs(jr)


def j_random(heur, task) -> float:
    return heur[task]["random"]["disc_mean"]


# ----------------------------------------------------------------------------
# lr selection + fresh learning gate
# ----------------------------------------------------------------------------


def stage_lr(args, plan, heur) -> dict:
    device = "cpu"
    seeds = plan["seeds"]["pilot"]
    runs = []
    for task in CORE_TASKS:
        for lr in LR_GRID:
            for s in seeds:
                runs.append(pilot_run(plan, "lr", task, "pg", s, lr=lr))
        for s in seeds:
            runs.append(pilot_run(plan, "gate", task, "ppo", s))
    run_batch(args, plan, runs, device)
    summ = summaries(args, runs)
    out = {"grid": list(LR_GRID), "rule": ("eligible = >=2/3 pilot seeds reach the gate threshold on the final "
                                           "100-episode evaluation and no failed seeds; choose the eligible lr "
                                           "with the highest mean discounted AUC"), "tasks": {}}
    for task in CORE_TASKS:
        thr = gate_threshold(plan, heur, task)
        rows = {}
        for lr in LR_GRID:
            rs = [v for v in summ.values() if v["spec"].task == task and v["spec"].method == "pg"
                  and v["spec"].overrides.get("actor_lr") == lr]
            fails = [v["run_id"] for v in rs if v["status"] != "complete"]
            finals = [v["final_precision_disc"] for v in rs]
            n_pass = sum(1 for f in finals if math.isfinite(f) and f >= thr)
            rows[f"{lr:g}"] = {"lr": lr, "auc": [v["disc_auc"] for v in rs], "final": finals,
                               "auc_mean": float(np.nanmean([v["disc_auc"] for v in rs])) if rs else float("nan"),
                               "n_pass": n_pass, "failed": fails, "eligible": n_pass >= 2 and not fails}
        elig = [r for r in rows.values() if r["eligible"]]
        chosen = max(elig, key=lambda r: r["auc_mean"])["lr"] if elig else None
        ppo = [v for v in summ.values() if v["spec"].task == task and v["spec"].method == "ppo"]
        ppo_final = [v["final_precision_disc"] for v in ppo]
        ppo_pass = sum(1 for f in ppo_final if math.isfinite(f) and f >= thr)
        out["tasks"][task] = {"threshold": thr, "lr_rows": rows, "chosen_lr": chosen,
                              "ppo_final": ppo_final, "ppo_auc": [v["disc_auc"] for v in ppo], "ppo_n_pass": ppo_pass,
                              "pg_passed": chosen is not None, "ppo_passed": ppo_pass >= 2,
                              "passed": chosen is not None and ppo_pass >= 2}
        log(f"lr/gate {task}: thr={thr:.3f} chosen={chosen} ppo_pass={ppo_pass} "
            + " ".join(f"{k}:auc={v['auc_mean']:.2f},pass={v['n_pass']}" for k, v in rows.items()))
    write_json(Path(args.results) / "pilot" / "lr_gate.json", out)
    return out


def stage_vtrace_check(args, plan, lr_res) -> dict:
    """Basic V-trace correctness: fresh (L=0) V-trace learns at the selected lr (informational)."""
    runs = []
    for task in CORE_TASKS:
        lr = lr_res["tasks"][task]["chosen_lr"]
        if lr is None:
            continue
        for s in plan["seeds"]["pilot"][:1]:  # one seed per task: a basic learning check, not a tuning run
            runs.append(pilot_run(plan, "vtrace_check", task, "vtrace", s, lr=lr))
    run_batch(args, plan, runs, "cpu")
    summ = summaries(args, runs)
    out = {task: {"auc": [v["disc_auc"] for v in summ.values() if v["spec"].task == task],
                  "final": [v["final_precision_disc"] for v in summ.values() if v["spec"].task == task]}
           for task in CORE_TASKS}
    write_json(Path(args.results) / "pilot" / "vtrace_check.json", out)
    return out


# ----------------------------------------------------------------------------
# lag gate
# ----------------------------------------------------------------------------


def kl_fraction(run: dict, lag: int, thr: float) -> tuple[int, int]:
    ms = [m for m in run["metrics"] if m["realized_lag"] >= lag]  # drop startup rounds
    return sum(1 for m in ms if m["kl_q_p_mean"] >= thr), len(ms)


def stage_lag(args, plan, lr_res) -> dict:
    g = plan["lags"]["kl_gate"]
    out = {"rule": f"smallest L in {plan['lags']['high_candidates']} whose TIS pilot runs (pooled over pilot seeds, "
                   f"startup rounds dropped) have >= {g['min_fraction_updates']:.0%} of updates with state-averaged "
                   f"KL(q||p) >= {g['threshold_nats']} nats", "tasks": {}}
    for task in CORE_TASKS:
        lr = lr_res["tasks"][task]["chosen_lr"]
        rows = {}
        chosen = None
        if lr is None:
            out["tasks"][task] = {"chosen_lag": None, "reason": "fresh learning gate failed", "rows": rows}
            continue
        for L in plan["lags"]["high_candidates"]:
            runs = [pilot_run(plan, "lag", task, "tis", s, lag=L, lr=lr) for s in plan["seeds"]["pilot"]]
            run_batch(args, plan, runs, "cpu")
            hit = tot = 0
            per_seed = []
            for r in runs:
                run = load_run(Path(args.results) / "runs" / r.spec.run_id)
                h, n = kl_fraction(run, L, g["threshold_nats"])
                hit, tot = hit + h, tot + n
                kls = [m["kl_q_p_mean"] for m in run["metrics"] if m["realized_lag"] >= L]
                per_seed.append({"seed": r.spec.seed, "fraction": h / n if n else float("nan"),
                                 "kl_median": float(np.median(kls)) if kls else float("nan"),
                                 "kl_p95": float(np.quantile(kls, 0.95)) if kls else float("nan")})
            frac = hit / tot if tot else 0.0
            rows[str(L)] = {"fraction": frac, "per_seed": per_seed, "passed": frac >= g["min_fraction_updates"]}
            log(f"lag {task} L={L}: fraction={frac:.3f} {per_seed}")
            if frac >= g["min_fraction_updates"]:
                chosen = L
                break
        passed = chosen is not None
        if chosen is None:
            chosen = max(plan["lags"]["high_candidates"])
        out["tasks"][task] = {"chosen_lag": chosen, "kl_gate_passed": passed, "rows": rows,
                              "note": None if passed else "no candidate lag reached the KL gate; high-lag results "
                                                          "must not be read as strong off-policy evidence"}
    write_json(Path(args.results) / "pilot" / "lag_gate.json", out)
    return out


# ----------------------------------------------------------------------------
# freeze
# ----------------------------------------------------------------------------


def stage_freeze(args, raw_plan, thr, heur, lr_res, lag_res, vt) -> None:
    cfg_dir = Path(args.configs_dir)
    prereg = cfg_dir / "preregistration.json"
    if prereg.exists() and not args.refreeze:
        log("preregistration already frozen; refusing to overwrite (use --refreeze with a logged reason)")
        return
    res = {"learner_device": thr["learner_device"],
           "high_lag": {t: lag_res["tasks"][t]["chosen_lag"] for t in CORE_TASKS},
           "task_overrides": {t: {"actor_lr": lr_res["tasks"][t]["chosen_lr"]} for t in CORE_TASKS
                              if lr_res["tasks"][t]["chosen_lr"] is not None},
           "provenance": {"lr_rule": lr_res["rule"], "lag_rule": lag_res["rule"],
                          "throughput_rule": "cpu unless cuda is >10% faster for the matched MC trainer"}}
    for t in CORE_TASKS:  # a task whose gate failed keeps a placeholder lag so planning still enumerates it
        if res["high_lag"][t] is None:
            res["high_lag"][t] = max(raw_plan["lags"]["high_candidates"])
    write_json(resolutions_path(cfg_dir), res)
    gate = {"tasks": {}}
    for t in CORE_TASKS:
        lt = lr_res["tasks"][t]
        reasons = []
        if not heur_gate_ok(heur, t):
            reasons.append("heuristic does not beat random by the required margin")
        if not lt["pg_passed"]:
            reasons.append("fresh PG did not reach the gate threshold for any lr")
        if not lt["ppo_passed"]:
            reasons.append("fresh PPO did not reach the gate threshold")
        gate["tasks"][t] = {"passed": not reasons, "reason": "; ".join(reasons),
                            "kl_gate_passed": lag_res["tasks"][t].get("kl_gate_passed"),
                            "threshold": lt["threshold"]}
    write_json(cfg_dir / "pilot_gate.json", gate)
    write_json(cfg_dir / "pilot_throughput.json", {"throughput": thr["throughput"],
                                                   "learner_device": thr["learner_device"]})
    plan = apply_resolutions(raw_plan, res)

    anchors = {}
    for t in CORE_TASKS:
        lr = lr_res["tasks"][t]["chosen_lr"]
        row = lr_res["tasks"][t]["lr_rows"].get(f"{lr:g}") if lr is not None else None
        fresh = float(np.nanmean(row["auc"])) if row else float("nan")
        jr = j_random(heur, t)
        gap = fresh - jr
        anchors[t] = {"random_auc": jr, "fresh_pg_auc": fresh, "random_to_fresh_gap": gap,
                      "meaningful_effect": plan["analysis"]["meaningful_effect_frac_of_gap"] * gap,
                      "degradation_scale": gap,
                      "gap_ok": bool(math.isfinite(gap) and gap > 0)}
    write_json(cfg_dir / "anchors.json", anchors)

    manifest_runs = []
    for phase in ("core", "distortion"):
        for r in plan_phase_runs(plan, phase, device=thr["learner_device"]):
            manifest_runs.append({**r.to_dict(), "phase": phase})
    led = ledger(args.results)
    fc = {}
    throughput = thr["throughput"]
    for phase in ("core", "distortion"):
        rs = plan_phase_runs(plan, phase)
        f = forecast(rs, throughput, float(plan["budget"]["forecast_reserve"]), thr["learner_device"])
        fc[phase] = {k: v for k, v in f.items() if k != "per_run_seconds"}
        fc[phase]["train_transitions"] = sum(r.nominal_steps for r in rs)
        fc[phase]["eval_transitions"] = sum(r.expected_eval_transitions for r in rs)
    fc["used_so_far"] = led["total"]
    fc["budget"] = plan["budget"]
    write_json(Path(args.results) / "pilot" / "resource_forecast.json", fc)

    write_json(cfg_dir / "run_manifest.json", {"plan_hash": plan_hash(plan), "runs": manifest_runs,
                                               "n_runs": len(manifest_runs)})
    pr = {
        "created_unix": time.time(), "plan_hash": plan_hash(plan), "experiment_plan_sha256": sha256_file(args.config),
        "pilot_files": {p.name: sha256_file(p) for p in [resolutions_path(cfg_dir), cfg_dir / "pilot_gate.json",
                                                          cfg_dir / "pilot_throughput.json", cfg_dir / "anchors.json"]},
        "primary": {"contrast": "TIS SC minus TIS at the task-resolved high lag", "tasks": list(CORE_TASKS),
                    "seeds": plan["seeds"]["confirm10"], "paired": True,
                    "metric": "discounted evaluation-return AUC: trapezoid on actual eval steps (step 0, every "
                              "crossed 50k threshold, final batch), linear interpolation to the frozen endpoint, "
                              "divided by the endpoint; 20 learner episodes on fixed eval seeds",
                    "endpoints": {t: auc_endpoint(plan["tasks"][t], plan["tasks"][t]["nominal_steps"])
                                  for t in CORE_TASKS},
                    "statistics": "mean paired difference; 95% Student-t interval (bootstrap percentile reported "
                                  "as secondary); exact two-sided sign-flip test; Holm across the two tasks",
                    "evidence_levels": ["interval excludes zero", "point estimate exceeds meaningful effect",
                                        "interval lower bound exceeds meaningful effect"],
                    "requires_all_10_pairs_complete": True},
        "secondary": {"contrast": "SC minus PG at high lag", "seeds": plan["seeds"]["confirm10"]},
        "exploratory": ["fresh PG control (5 seeds)", "medium lag L=4 four actors (5 seeds)",
                        "V-trace L in {0, high} (5 seeds, native reference)", "fresh PPO (5 seeds, native reference)",
                        "sampler distortion KL in {0.01, 0.1} (5 seeds)"],
        "lags": res["high_lag"], "medium_lag": plan["lags"]["medium"], "actor_lr": res["task_overrides"],
        "hyperparameters": plan["defaults"], "methods": plan["methods"], "anchors": anchors,
        "secondary_metrics": ["undiscounted AUC", "mean of last five evaluations", "final 100-episode evaluation",
                              "sampler (behavior) evaluation", "failure rate", "degradation events"],
        "degradation_rule": plan["analysis"]["degradation_rule"],
        "stopping_rules": ["each run trains to its nominal complete-batch budget",
                           "NaN/Inf -> numerical_failure (terminal, AUC missing, no replacement seed)",
                           "budget exhaustion -> budget_censored (AUC missing)",
                           "no changes to reward, environment, baseline, SC coefficient, clip cap, eval window or "
                           "seeds after confirmatory runs start; bug fixes require a version bump and a rerun list"],
        "budget": plan["budget"], "forecast": fc, "learner_device": thr["learner_device"],
        "kl_gate": {t: lag_res["tasks"][t].get("kl_gate_passed") for t in CORE_TASKS},
        "pilot_gate": gate, "versions": version_info(),
        "evaluation_seeds": {"confirmatory_base": plan["seeds"]["eval_env_seed_base"],
                             "pilot_offset": "pilot/dev runs use +500000 within each task window (held out from "
                                             "confirmatory evaluation seeds)"},
    }
    write_json(prereg, pr)
    for f in (prereg, cfg_dir / "run_manifest.json"):
        f.with_suffix(".sha256").write_text(f"{sha256_file(f)}  {f.name}\n")
    write_pilot_report(args, plan, thr, heur, lr_res, lag_res, vt, anchors, fc, gate)
    log(f"frozen: plan_hash={pr['plan_hash'][:12]} runs={len(manifest_runs)}")


def heur_gate_ok(heur, task) -> bool:
    return heur["queue_switch"]["gate"]["passed"] if task == "queue_switch" else True


def write_pilot_report(args, plan, thr, heur, lr_res, lag_res, vt, anchors, fc, gate) -> None:
    L = ["# Pilot report", "",
         "Generated by scripts/pilot.py from raw pilot runs (pilot seeds 0,1,2; never reused for confirmation).", ""]
    L += ["## Throughput (measured, 2 concurrent workers)", "",
          "| task/trainer/device | train steps/s | eval s/point | overhead s | peak VRAM MB | cpu s | wall s |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for k, m in sorted(thr["throughput"].items()):
        L.append(f"| {k} | {m['train_steps_per_sec']:.0f} | {m['eval_seconds_per_point']:.2f} | "
                 f"{m['checkpoint_seconds']:.1f} | {m['peak_vram_bytes'] / 2**20:.0f} | {m['cpu_seconds']:.1f} | "
                 f"{m['wall_seconds']:.1f} |")
    L += ["", f"Learner device: **{thr['learner_device']}** (matched MC seconds per 0.5M: "
              f"{ {k: round(v, 1) for k, v in thr['core_mc_seconds_per_0.5M'].items()} })", ""]
    q = heur["queue_switch"]
    L += ["## Heuristic gate (QueueSwitch, 128 paired gate seeds, discounted return)", "",
          "| policy | J (disc) | SE | undiscounted |", "|---|---:|---:|---:|"]
    for k in ("random", "round_robin", "hysteresis"):
        L.append(f"| {k} | {q[k]['disc_mean']:.3f} | {q[k]['disc_se']:.3f} | {q[k]['undisc_mean']:.2f} |")
    L += ["", f"Paired hysteresis - random: {q['gate']['paired_improvement_mean']:.3f} "
              f"(required {q['gate']['required']:.3f}) -> {'PASS' if q['gate']['passed'] else 'FAIL'}", "",
          f"Reacher uniform-random policy: J = {heur['reacher']['random']['disc_mean']:.3f} "
          f"(SE {heur['reacher']['random']['disc_se']:.3f}). Note: the gate threshold 0.2|J_random| is weak because "
          "the initial Gaussian policy (log std -0.5, tanh) already beats uniform random; improvement over the "
          "step-0 policy is reported alongside.", ""]
    L += ["## Actor learning-rate selection (fresh PG) and fresh learning gate", "", f"Rule: {lr_res['rule']}.",
          "", "Disclosure: before the grid was fixed, a development probe (results/dev, pilot seed 0 only, "
              "lr 3e-4 / 1e-3 / 3e-3; it predates the pilot/confirmatory evaluation-seed split, so it was scored on the "
              "evaluation seeds later designated confirmatory) showed that the plan default "
              "3e-4 barely learns in 0.5M steps with one actor update per batch; the grid was therefore set to "
              "{3e-4, 1e-3, 3e-3} for every task. Pilot runs are evaluated on seeds disjoint from the confirmatory "
              "evaluation seeds.", ""]
    for t, r in lr_res["tasks"].items():
        L += [f"### {t} (gate threshold J >= {r['threshold']:.3f})", "",
              "| lr | AUC per seed | final (100 ep) per seed | seeds passing | eligible |", "|---|---|---|---:|---|"]
        for k, row in r["lr_rows"].items():
            L.append(f"| {k} | {', '.join(f'{x:.2f}' for x in row['auc'])} | "
                     f"{', '.join(f'{x:.2f}' for x in row['final'])} | {row['n_pass']} | {row['eligible']} |")
        L += ["", f"Chosen lr: **{r['chosen_lr']}**; fresh PPO finals {', '.join(f'{x:.2f}' for x in r['ppo_final'])}"
                  f" ({r['ppo_n_pass']} passing) -> gate {'PASS' if r['passed'] else 'FAIL'}", ""]
        if r["chosen_lr"] is not None and r["chosen_lr"] == max(lr_res["grid"]):
            L += ["Note: the selected lr is the largest grid value. The grid was fixed before the pilot and was not "
                  "extended after seeing these results, so a larger lr might learn faster; with one actor update per "
                  "batch the matched actors are update-limited relative to PPO's multi-epoch native recipe.", ""]
    if vt:
        L += ["## V-trace basic check (fresh, informational)", ""]
        for t, v in vt.items():
            L.append(f"- {t}: AUC {', '.join(f'{x:.2f}' for x in v['auc'])}; final "
                     f"{', '.join(f'{x:.2f}' for x in v['final'])}")
        L.append("")
    L += ["## High-lag selection (TIS, KL gate)", "", f"Rule: {lag_res['rule']}.", ""]
    for t, r in lag_res["tasks"].items():
        for Lg, row in r["rows"].items():
            L.append(f"- {t} L={Lg}: fraction {row['fraction']:.3f}; per seed "
                     + "; ".join(f"s{p['seed']}: frac {p['fraction']:.2f}, median KL {p['kl_median']:.2e}, "
                                 f"p95 {p['kl_p95']:.2e}" for p in row["per_seed"]))
        L.append(f"- **{t}: high lag = {r['chosen_lag']}** (KL gate passed: {r.get('kl_gate_passed')})"
                 + (f" -- {r['note']}" if r.get("note") else ""))
    L += ["", "## Normalisation anchors", "", "| task | random AUC | fresh PG AUC | gap | meaningful effect (5%) |",
          "|---|---:|---:|---:|---:|"]
    for t, a in anchors.items():
        L.append(f"| {t} | {a['random_auc']:.3f} | {a['fresh_pg_auc']:.3f} | {a['random_to_fresh_gap']:.3f} | "
                 f"{a['meaningful_effect']:.3f} |")
    L += ["", "## Resource forecast", ""]
    for ph in ("core", "distortion"):
        f = fc[ph]
        L.append(f"- {ph}: {f['train_transitions']:,} train transitions, ~{f['eval_transitions']:,} eval transitions, "
                 f"forecast {f['forecast_seconds'] / 3600:.2f} h wall-equivalent (x{f['reserve']}), "
                 f"{f['forecast_device_hours']:.2f} reserved GPU h")
    u = fc["used_so_far"]
    L.append(f"- used so far (all phases incl. dev): {u['train_transitions']:,} train, {u['eval_transitions']:,} eval "
             f"transitions, {u['gpu_hours']:.3f} GPU h, {u['wall_seconds'] / 3600:.2f} h run wall time")
    L += ["", "## Gate summary", ""]
    for t, g in gate["tasks"].items():
        L.append(f"- {t}: {'PASS' if g['passed'] else 'FAIL'} {g['reason']}")
    (Path(args.results) / "pilot").mkdir(parents=True, exist_ok=True)
    (Path(args.results) / "pilot" / "pilot_report.md").write_text("\n".join(L) + "\n")


def random_policy_minigrid(plan, task: str, n: int = 100) -> dict:
    """Uniform-random policy on held-out gate seeds: the random anchor for the transfer task."""
    from sc_rl.envs import make_batch_env

    t = plan["tasks"][task]
    env = make_batch_env(t, n)
    base = int(plan["seeds"]["gate_env_seed_base"]) + 70_000
    env.reset([base + i for i in range(n)])
    rng = np.random.default_rng(base)
    G, S, steps = np.zeros(n), np.zeros(n, dtype=bool), 0
    for k in range(env.horizon):
        act = env.active.copy()
        if not act.any():
            break
        _, r, _, _, info = env.step(rng.integers(0, env.n_actions, size=n))
        G[act] += t["gamma"] ** k * r[act]
        S |= info["success"]
        steps += int(act.sum())
    return {"disc_mean": float(G.mean()), "success_rate": float(S.mean()), "transitions": steps}


def stage_transfer(args, raw) -> None:
    """Optional MiniGrid transfer: prerequisites, budget, fresh-PPO learnability, lr, lag, freeze an addendum."""
    from sc_rl.config import load_resolved, transfer_resolutions_path
    from sc_rl.scheduler import remaining_budget

    cfg_dir, res_dir = Path(args.configs_dir), Path(args.results)
    _, core_plan, _ = load_resolved(args.config, args.configs_dir)
    open_runs = [r.spec.run_id for r in plan_phase_runs(core_plan, "core") if r.priority == 0
                 and run_status(res_dir, r.spec.run_id) not in ("complete", "numerical_failure", "budget_censored")]
    out = {"hypothesis": raw["phases"]["transfer"]["hypothesis"], "passed": False}
    if open_runs:
        out["reason"] = f"core primary block not finished ({len(open_runs)} open runs)"
        write_json(cfg_dir / "transfer_gate.json", out)
        log(out["reason"])
        return
    gate_cfg = raw["pilot"]["learning_gate"]["minigrid_doorkey"]
    seeds = raw["seeds"]["pilot"]
    nominal = int(raw["tasks"]["minigrid_doorkey"]["nominal_steps"])
    n_cand = len(raw["lags"]["high_candidates"])
    # shortest path (first env passes, first lag passes); the executor enforces the phase caps run by run and
    # marks anything beyond them budget_censored, so a longer path can stop early but never overspend
    est_pilot = nominal * len(seeds) * (1 + len(LR_GRID) + 1)
    out["pilot_worst_case_transitions"] = nominal * len(seeds) * (len(gate_cfg["env_order"]) + len(LR_GRID) + n_cand)
    est_confirm = nominal * 25
    led = ledger(res_dir)
    rem = remaining_budget(core_plan, led, "transfer")
    rem_p = remaining_budget(core_plan, led, "pilot_transfer")
    out["budget"] = {"remaining": rem, "remaining_pilot_transfer": rem_p, "pilot_shortest_path": est_pilot,
                     "confirmatory": est_confirm}
    if rem["train_transitions"] < est_pilot + est_confirm or rem_p["phase_train_transitions"] < est_pilot \
            or rem["phase_train_transitions"] < est_confirm:
        out["reason"] = (f"insufficient budget: remaining {rem['train_transitions']:,} < worst-case pilot "
                         f"{est_pilot:,} + confirmatory {est_confirm:,} train transitions")
        write_json(cfg_dir / "transfer_gate.json", out)
        log(out["reason"])
        return
    thr = float(gate_cfg["success_rate"])

    def n_success(runs):
        sm = summaries(args, runs)
        finals = [v["final_precision_success"] for v in sm.values()]
        fails = [v["run_id"] for v in sm.values() if v["status"] != "complete"]
        aucs = [v["disc_auc"] for v in sm.values()]
        return sum(1 for f in finals if f is not None and math.isfinite(f) and f >= thr), finals, aucs, fails

    chosen_task, rows = None, {}
    for task in gate_cfg["env_order"]:
        runs = [pilot_run(raw, "transfer_ppo", task, "ppo", s, phase="pilot_transfer") for s in seeds]
        run_batch(args, raw, runs, "cpu", "pilot_transfer")
        k, finals, aucs, fails = n_success(runs)
        rows[task] = {"ppo_success": finals, "ppo_auc": aucs, "n_pass": k, "failed": fails}
        log(f"transfer PPO {task}: success {finals}")
        if k >= int(gate_cfg["min_seeds"]) and not fails:
            chosen_task = task
            break
    out["env_rows"] = rows
    if chosen_task is None:
        out["reason"] = "fresh PPO did not reach 70% success on >= 2 of 3 pilot seeds for 6x6 nor the 5x5 fallback"
        write_json(cfg_dir / "transfer_gate.json", out)
        log(out["reason"])
        return
    lr_rows = {}
    for lr in LR_GRID:
        runs = [pilot_run(raw, "transfer_lr", chosen_task, "pg", s, lr=lr, phase="pilot_transfer") for s in seeds]
        run_batch(args, raw, runs, "cpu", "pilot_transfer")
        k, finals, aucs, fails = n_success(runs)
        lr_rows[f"{lr:g}"] = {"lr": lr, "success": finals, "auc": aucs, "n_pass": k, "failed": fails,
                              "auc_mean": float(np.nanmean(aucs)), "eligible": k >= 2 and not fails}
        log(f"transfer PG lr={lr:g}: success {finals}")
    out["lr_rows"] = lr_rows
    elig = [r for r in lr_rows.values() if r["eligible"]]
    if not elig:
        out["reason"] = "fresh matched PG reached 70% success on < 2 pilot seeds at every lr: TIS / TIS SC would be " \
                        "compared in a regime where neither learns"
        write_json(cfg_dir / "transfer_gate.json", out)
        log(out["reason"])
        return
    lr = max(elig, key=lambda r: r["auc_mean"])["lr"]
    g = raw["lags"]["kl_gate"]
    lag_rows, lag = {}, None
    for L in raw["lags"]["high_candidates"]:
        runs = [pilot_run(raw, "transfer_lag", chosen_task, "tis", s, lag=L, lr=lr, phase="pilot_transfer") for s in seeds]
        run_batch(args, raw, runs, "cpu", "pilot_transfer")
        hit = tot = 0
        for r in runs:
            h, n = kl_fraction(load_run(res_dir / "runs" / r.spec.run_id), L, g["threshold_nats"])
            hit, tot = hit + h, tot + n
        frac = hit / tot if tot else 0.0
        lag_rows[str(L)] = {"fraction": frac, "passed": frac >= g["min_fraction_updates"]}
        log(f"transfer lag L={L}: fraction {frac:.3f}")
        if frac >= g["min_fraction_updates"]:
            lag = L
            break
    kl_ok = lag is not None
    lag = lag if kl_ok else max(raw["lags"]["high_candidates"])
    rnd = random_policy_minigrid(raw, chosen_task)
    record_extra_session(args.results, {"phase": "pilot", "what": "transfer_random_anchor", "wall_seconds": 0.0,
                                        "cpu_seconds": 0.0, "eval_transitions": rnd["transitions"],
                                        "train_transitions": 0, "gpu_reserved_seconds": 0.0})
    best = lr_rows[f"{lr:g}"]
    gap = float(np.nanmean(best["auc"])) - rnd["disc_mean"]
    res = {"transfer_task": chosen_task, "high_lag": {chosen_task: lag},
           "task_overrides": {chosen_task: {"actor_lr": lr}}}
    write_json(transfer_resolutions_path(cfg_dir), res)
    _, tplan, _ = load_resolved(args.config, args.configs_dir, include_transfer=True)
    runs = plan_phase_runs(tplan, "transfer", device="cpu")
    write_json(cfg_dir / "run_manifest_transfer.json", {"plan_hash": plan_hash(tplan), "n_runs": len(runs),
                                                        "runs": [{**r.to_dict(), "phase": "transfer"} for r in runs]})
    anchors = {chosen_task: {"random_auc": rnd["disc_mean"], "random_success": rnd["success_rate"],
                             "fresh_pg_auc": float(np.nanmean(best["auc"])), "random_to_fresh_gap": gap,
                             "meaningful_effect": raw["analysis"]["meaningful_effect_frac_of_gap"] * gap,
                             "degradation_scale": gap, "gap_ok": bool(math.isfinite(gap) and gap > 0)}}
    write_json(cfg_dir / "anchors_transfer.json", anchors)
    out.update({"passed": True, "transfer_task": chosen_task, "actor_lr": lr, "high_lag": lag, "kl_gate_passed": kl_ok,
                "lag_rows": lag_rows, "random": rnd})
    write_json(cfg_dir / "transfer_gate.json", out)
    pr = {"created_unix": time.time(), "plan_hash": plan_hash(tplan), "hypothesis": out["hypothesis"],
          "primary": {"contrast": "TIS SC minus TIS at the resolved high lag", "task": chosen_task,
                      "seeds": raw["seeds"]["confirm10"], "metric": "discounted eval-return AUC to the frozen endpoint"},
          "reference": "fresh PPO, 5 seeds", "anchors": anchors, "gate": out,
          "core_preregistration_sha256": (cfg_dir / "preregistration.sha256").read_text().split()[0],
          "files": {f.name: sha256_file(f) for f in [transfer_resolutions_path(cfg_dir), cfg_dir / "transfer_gate.json",
                                                     cfg_dir / "anchors_transfer.json"]},
          "versions": version_info()}
    write_json(cfg_dir / "preregistration_transfer.json", pr)
    for f in (cfg_dir / "preregistration_transfer.json", cfg_dir / "run_manifest_transfer.json"):
        f.with_suffix(".sha256").write_text(f"{sha256_file(f)}  {f.name}\n")
    log(f"transfer frozen: task={chosen_task} lr={lr} lag={lag} kl_ok={kl_ok} runs={len(runs)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all",
                    choices=["all", "throughput", "heuristics", "lr", "lag", "freeze", "transfer"])
    ap.add_argument("--gpus", default="0,1", help="GPU slots for the cuda throughput comparison ('' to skip)")
    ap.add_argument("--results", default="results")
    ap.add_argument("--configs-dir", default="configs")
    ap.add_argument("--refreeze", action="store_true")
    args = ap.parse_args()
    raw = load_plan(args.config)
    pdir = Path(args.results) / "pilot"
    pdir.mkdir(parents=True, exist_ok=True)
    if args.stage == "transfer":
        stage_transfer(args, raw)
        return 0
    stages = ["throughput", "heuristics", "lr", "lag", "freeze"] if args.stage == "all" else [args.stage]

    def load(name):
        p = pdir / f"{name}.json"
        return read_json(p) if p.exists() else None

    thr = stage_throughput(args, raw) if "throughput" in stages else load("throughput")
    heur = stage_heuristics(args, raw) if "heuristics" in stages else load("heuristics")
    if "lr" in stages:
        if heur is None:
            raise SystemExit("run --stage heuristics first")
        lr_res = stage_lr(args, raw, heur)
        vt = stage_vtrace_check(args, raw, lr_res)
    else:
        lr_res, vt = load("lr_gate"), load("vtrace_check")
    if "lag" in stages:
        if lr_res is None:
            raise SystemExit("run --stage lr first")
        lag_res = stage_lag(args, raw, lr_res)
    else:
        lag_res = load("lag_gate")
    if "freeze" in stages:
        missing = [n for n, v in (("throughput", thr), ("heuristics", heur), ("lr_gate", lr_res),
                                  ("lag_gate", lag_res)) if v is None]
        if missing:
            raise SystemExit(f"cannot freeze, missing pilot stages: {missing}")
        stage_freeze(args, raw, thr, heur, lr_res, lag_res, vt)
    write_json(Path(args.results) / "resources" / "ledger.json", ledger(args.results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
