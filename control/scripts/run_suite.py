#!/usr/bin/env python
"""Execute a budgeted experiment phase from the frozen manifest.

Checks, in order: oracle gate, pilot gates, pilot resolutions, frozen
preregistration + run manifest hashes, phase prerequisites, devices, remaining
budget and resume state.  --dry-run lists runs, forecast cost and skip reasons
without launching anything.  Run ids are stable, so re-invoking resumes
interrupted runs instead of re-billing completed ones.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sc_rl.config import load_resolved, plan_hash, unresolved  # noqa: E402
from sc_rl.scheduler import (execute, forecast, ledger, plan_phase_runs, remaining_budget, run_status,  # noqa: E402
                             runs_to_execute)
from sc_rl.utils import read_json, sha256_file, write_json  # noqa: E402


def check_gates(args, plan: dict, phase: str) -> tuple[list[str], dict]:
    """Return (fatal errors, per-task skip reasons)."""
    errors, task_skip = [], {}
    res_dir, cfg_dir = Path(args.results), Path(args.configs_dir)
    og = res_dir / "oracles" / "oracle_gate.json"
    if not og.exists() or not read_json(og).get("all_passed"):
        errors.append(f"oracle gate not passed ({og}); run scripts/run_oracles.py")
    for item in unresolved(plan):
        errors.append(f"unresolved pilot value: {item}")
    pg = cfg_dir / "pilot_gate.json"
    if not pg.exists():
        errors.append(f"pilot gate missing ({pg}); run scripts/pilot.py")
    else:
        gate = read_json(pg)
        for task, g in gate.get("tasks", {}).items():
            if not g.get("passed"):
                task_skip[task] = f"learning gate failed: {g.get('reason', '')}"
            elif phase == "core" and g.get("kl_gate_passed") is False and not args.allow_tiny_kl:
                # PROPOSAL 9: core is released only when fresh learning AND real mismatch pass
                task_skip[task] = ("KL lag gate failed (tiny realized mismatch); rerun with --allow-tiny-kl to run it "
                                   "as explicitly caveated evidence")
    prereg, manifest = cfg_dir / "preregistration.json", cfg_dir / "run_manifest.json"
    frozen = [prereg, manifest]
    if phase == "transfer":
        frozen += [cfg_dir / "preregistration_transfer.json", cfg_dir / "run_manifest_transfer.json"]
    for f in frozen:
        if not f.exists():
            errors.append(f"frozen file missing: {f}")
            continue
        h = f.with_suffix(".sha256")
        if not h.exists() or h.read_text().split()[0] != sha256_file(f):
            errors.append(f"hash mismatch or missing for {f}")
    if phase != "transfer" and prereg.exists():
        pr = read_json(prereg)
        if pr.get("plan_hash") != plan_hash(plan):
            errors.append("resolved experiment plan differs from the frozen preregistration (plan_hash mismatch)")
        for name, h in pr.get("pilot_files", {}).items():
            f = cfg_dir / name
            if not f.exists() or sha256_file(f) != h:
                errors.append(f"frozen pilot file {name} changed or missing since preregistration")
    for req in plan["phases"][phase].get("requires", []):
        req_runs = [r for r in plan_phase_runs(plan, req) if r.priority == 0]
        incomplete = [r.spec.run_id for r in req_runs
                      if run_status(res_dir, r.spec.run_id) not in ("complete", "numerical_failure")]
        if incomplete:
            errors.append(f"phase {phase} requires {req} primary block finished; {len(incomplete)} runs open")
    tpr = cfg_dir / "preregistration_transfer.json"
    if phase == "transfer" and tpr.exists():
        t = read_json(tpr)
        if t.get("plan_hash") != plan_hash(plan):
            errors.append("resolved transfer plan differs from preregistration_transfer.json")
        for name, h in t.get("files", {}).items():
            if not (cfg_dir / name).exists() or sha256_file(cfg_dir / name) != h:
                errors.append(f"frozen transfer file {name} changed or missing")
    if phase == "transfer":
        tg = cfg_dir / "transfer_gate.json"
        if tg.exists() and read_json(tg).get("passed") and read_json(tg).get("kl_gate_passed") is False \
                and not args.allow_tiny_kl:
            errors.append("transfer KL lag gate failed (tiny realized mismatch); use --allow-tiny-kl to run caveated")
        if not tg.exists() or not read_json(tg).get("passed"):
            errors.append("transfer gate (MiniGrid fresh PPO learnability + hypothesis) not passed; "
                          "run scripts/pilot.py --stage transfer")
    return errors, task_skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="experiment_plan.yaml")
    ap.add_argument("--phase", required=True, choices=["core", "distortion", "transfer"])
    ap.add_argument("--gpus", default="0,1", help="comma-separated device slots (max 2); one run per slot")
    ap.add_argument("--results", default="results")
    ap.add_argument("--configs-dir", default="configs")
    ap.add_argument("--dry-run", action="store_true", help="list runs, forecast and skip reasons only")
    ap.add_argument("--retry-errors", action="store_true", help="resume runs whose status is 'error' (after a fix)")
    ap.add_argument("--limit", type=int, default=None, help="launch at most N runs this invocation")
    ap.add_argument("--blocks", default=None, help="comma-separated block names to restrict to")
    ap.add_argument("--allow-tiny-kl", action="store_true",
                    help="run core blocks for a task whose KL lag gate failed (results are caveated)")
    args = ap.parse_args()

    raw, plan, res = load_resolved(args.config, args.configs_dir, include_transfer=args.phase == "transfer")
    slots = [s for s in args.gpus.split(",") if s != ""]
    if len(slots) > int(plan["resources"]["max_gpu_workers"]):
        print(f"refusing: at most {plan['resources']['max_gpu_workers']} device slots allowed")
        return 2
    device = plan["resources"]["learner_device"]
    if device == "cuda":
        import torch

        n = torch.cuda.device_count()
        bad = [s for s in slots if not s.isdigit() or int(s) >= n]
        if bad:
            print(f"refusing: GPU slots {bad} not available (device_count={n})")
            return 2

    errors, task_skip = check_gates(args, plan, args.phase)
    runs = plan_phase_runs(plan, args.phase, device="cpu" if device != "cuda" else "cuda:0")
    if args.blocks:
        keep = set(args.blocks.split(","))
        runs = [r for r in runs if r.spec.block in keep]
    manifest_path = Path(args.configs_dir) / ("run_manifest_transfer.json" if args.phase == "transfer"
                                              else "run_manifest.json")
    if manifest_path.exists():
        man = {m["run_id"]: m for m in read_json(manifest_path)["runs"]}
        for r in runs:
            m = man.get(r.spec.run_id)
            if m is None:
                r.skip_reason = "not in frozen run manifest"
            elif m["config_hash"] != r.config_hash:
                r.skip_reason = "config hash differs from frozen manifest"
    for r in runs:
        if r.spec.task in task_skip and not r.skip_reason:
            r.skip_reason = task_skip[r.spec.task]
    results_dir = Path(args.results)
    todo, skipped = runs_to_execute(runs, results_dir, args.retry_errors)

    led = ledger(results_dir)
    rem = remaining_budget(plan, led, args.phase)
    thr_path = Path(args.configs_dir) / "pilot_throughput.json"
    throughput = read_json(thr_path)["throughput"] if thr_path.exists() else {}
    fc = forecast(todo, throughput, float(plan["budget"]["forecast_reserve"]), device)
    need_tr = sum(r.nominal_steps for r in todo)
    need_ev = sum(r.expected_eval_transitions for r in todo)

    # budget-driven reduction: drop the lowest-priority blocks first, never the primary block (priority 0)
    dropped = []
    budget_warning = None
    while todo and (need_tr > min(rem["train_transitions"], rem["phase_train_transitions"])
                    or need_ev > rem["eval_transitions"]
                    or fc["forecast_device_hours"] > min(rem["gpu_hours"], rem["phase_gpu_hours"])):
        worst = max(r.priority for r in todo)
        if worst == 0:
            budget_warning = ("even the primary block does not fit the remaining budget: "
                              f"needs {need_tr:,} train / {need_ev:,} eval transitions, "
                              f"{fc['forecast_device_hours']:.2f} GPU h; remaining {rem}")
            break
        dropped += [r for r in todo if r.priority == worst]
        todo = [r for r in todo if r.priority != worst]
        fc = forecast(todo, throughput, float(plan["budget"]["forecast_reserve"]), device)
        need_tr = sum(r.nominal_steps for r in todo)
        need_ev = sum(r.expected_eval_transitions for r in todo)
    for r in dropped:
        skipped.append((r, "dropped: forecast exceeds remaining budget (lower priority than primary pair)"))
    if args.limit is not None:
        for r in todo[args.limit:]:
            skipped.append((r, f"deferred by --limit {args.limit}"))
        todo = todo[: args.limit]

    print(f"phase={args.phase} device={device} slots={slots} plan_hash={plan_hash(plan)[:12]}")
    print(f"remaining budget: {json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in rem.items()})}")
    print(f"to run: {len(todo)} runs, {need_tr:,} train transitions, ~{need_ev:,} eval transitions, "
          f"forecast {fc['forecast_seconds'] / 3600:.2f} h wall (x{fc['reserve']}), "
          f"{fc['forecast_device_hours']:.2f} reserved GPU h; concurrent workers {min(len(slots), 2)}")
    if fc["missing_throughput"]:
        print(f"  (no pilot throughput for {fc['missing_throughput']})")
    for r in todo:
        st = run_status(results_dir, r.spec.run_id) or "new"
        print(f"  RUN  {r.spec.run_id:70s} {st:12s} {r.nominal_steps:>9,d} "
              f"{fc['per_run_seconds'].get(r.spec.run_id, float('nan')):8.0f}s")
    for r, why in skipped:
        print(f"  SKIP {r.spec.run_id:70s} {why}")
    if budget_warning:
        print(f"BUDGET WARNING: {budget_warning}")
    if errors:
        print("GATES NOT PASSED:")
        for e in errors:
            print(f"  - {e}")
    plan_out = results_dir / "suite" / f"{args.phase}_plan_{'dry' if args.dry_run else 'exec'}.json"
    write_json(plan_out, {"phase": args.phase, "errors": errors, "remaining": rem, "forecast": fc,
                          "budget_warning": budget_warning,
                          "todo": [r.to_dict() for r in todo],
                          "skipped": [{**r.to_dict(), "why": why} for r, why in skipped],
                          "generated_unix": time.time()})
    if args.dry_run:
        return 0 if not errors else 1
    if errors:
        print("refusing to execute")
        return 1
    if args.retry_errors:
        for r in todo:
            st_path = results_dir / "runs" / r.spec.run_id / "status.json"
            if st_path.exists() and read_json(st_path)["state"] == "error":
                write_json(st_path, {**read_json(st_path), "state": "retry_pending"})
    prereg_hash = (Path(args.configs_dir) / ("preregistration_transfer.sha256" if args.phase == "transfer"
                                             else "preregistration.sha256")).read_text().split()[0]
    summary = execute(todo, slots, args.config, results_dir, args.configs_dir, device, plan, args.phase,
                      extra_manifest={"preregistration_sha256": prereg_hash, "plan_hash": plan_hash(plan)},
                      log=lambda s: print(time.strftime("%H:%M:%S"), s, flush=True),
                      per_run_seconds=fc["per_run_seconds"])
    write_json(results_dir / "suite" / f"{args.phase}_exec_{int(time.time())}.json", summary)
    write_json(results_dir / "resources" / "ledger.json", ledger(results_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
