"""Run planning, budget ledger, forecasts and the two-worker executor.

Budget accounting (PROPOSAL.md 9): reserved-device GPU hours = process wall time
x devices held; CPU-only runs hold no GPU but count toward transition budgets
and wall-time reports.  Every session of every run (pilot, dev, oracle, core,
re-runs after bug fixes) is summed from results/**/resources/session_*.json.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import lag_value
from .harness import TERMINAL_STATES, RunSpec, make_run_id, resolve_run_config, run_resource_totals
from .utils import read_json, sha256_obj, write_json

TASK_ORDER = ("queue_switch", "reacher", "minigrid_doorkey", "minigrid_doorkey_5x5")
NOT_BUDGETED = ("tests",)


@dataclass
class PlannedRun:
    spec: RunSpec
    priority: int
    order: tuple
    nominal_steps: int
    trainer: str
    config_hash: str
    expected_eval_transitions: int
    auc_endpoint: int = 0
    skip_reason: str | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"run_id": self.spec.run_id, "spec": self.spec.to_dict(), "priority": self.priority,
                "nominal_steps": self.nominal_steps, "trainer": self.trainer, "config_hash": self.config_hash,
                "expected_eval_transitions": self.expected_eval_transitions, "auc_endpoint": self.auc_endpoint,
                "skip_reason": self.skip_reason}


def expected_eval_transitions(plan: dict, task: str, nominal: int, has_sampler_eval: bool) -> int:
    t = plan["tasks"][task]
    ev = t["eval"]
    n_points = 1 + nominal // int(ev["interval_steps"]) + 1  # step0 + thresholds + final batch
    per = int(ev["episodes"]) * int(t["horizon"])
    total = n_points * per * (2 if has_sampler_eval else 1) + int(ev["final_episodes"]) * int(t["horizon"])
    return total


def plan_phase_runs(plan: dict, phase: str, device: str = "cpu") -> list[PlannedRun]:
    ph = plan["phases"][phase]
    out: list[PlannedRun] = []
    for blk in ph["blocks"]:
        seeds = plan["seeds"][blk["seeds"]]
        lags = blk["lag"] if isinstance(blk["lag"], list) else [blk["lag"]]
        dkls = blk.get("distortion_kl", [None])
        for si, seed in enumerate(seeds):
            for task in blk["tasks"]:
                for lag_label in lags:
                    for dkl in dkls:
                        for mi, method in enumerate(blk["methods"]):
                            try:
                                lag = lag_value(plan, lag_label, task)
                            except Exception as e:  # unresolved lag
                                lag, reason = -1, str(e)
                            else:
                                reason = None
                            rid = make_run_id(phase, blk["name"], task, method, seed, lag, dkl)
                            spec = RunSpec(run_id=rid, phase=phase, block=blk["name"], task=task, method=method,
                                           seed=seed, lag=max(lag, 0), distortion_kl=dkl, device=device)
                            trainer = plan["methods"][method]["trainer"]
                            cfg = resolve_run_config(plan, spec)
                            nominal = int(cfg["nominal_steps"])
                            if not plan["tasks"][task].get("variable_length"):
                                nominal = int(cfg["rounds"]) * int(cfg["batch_transitions_max"])
                            has_samp = (lag > 0 or dkl is not None) and trainer != "ppo"
                            out.append(PlannedRun(
                                spec=spec, priority=int(blk["priority"]),
                                order=(int(blk["priority"]), si, TASK_ORDER.index(task), str(lag_label), str(dkl), mi),
                                nominal_steps=nominal, trainer=trainer, config_hash=sha256_obj(cfg),
                                expected_eval_transitions=expected_eval_transitions(plan, task, nominal, has_samp),
                                auc_endpoint=int(cfg["auc_endpoint"]), skip_reason=reason))
    out.sort(key=lambda r: r.order)
    return out


# ----------------------------------------------------------------------------
# Ledger
# ----------------------------------------------------------------------------


def run_status(results_dir: Path, run_id: str) -> str | None:
    p = Path(results_dir) / "runs" / run_id / "status.json"
    return read_json(p)["state"] if p.exists() else None


def ledger(results_dir: str | Path) -> dict:
    """Sum all recorded consumption under results/ (every phase, incl. dev/smoke/pilot)."""
    results_dir = Path(results_dir)
    by_phase: dict[str, dict] = {}
    runs = []
    for res_dir in sorted(results_dir.glob("**/runs/*/resources")):
        run_dir = res_dir.parent
        if "followup" in run_dir.parts[len(results_dir.parts):]:
            continue  # the follow-up study (results/followup) keeps its own ledger
        tot = run_resource_totals(run_dir)
        man = run_dir / "manifest.json"
        phase = read_json(man)["run"]["phase"] if man.exists() else "unknown"
        if "dev" in run_dir.parts[len(results_dir.parts):]:
            phase = "dev"
        st = run_dir / "status.json"
        state = read_json(st)["state"] if st.exists() else "unknown"
        runs.append({"run_id": run_dir.name, "phase": phase, "state": state, **tot})
        agg = by_phase.setdefault(phase, {"runs": 0, "wall_seconds": 0.0, "cpu_seconds": 0.0,
                                          "gpu_reserved_seconds": 0.0, "train_transitions": 0,
                                          "eval_transitions": 0})
        agg["runs"] += 1
        for k in ("wall_seconds", "cpu_seconds", "gpu_reserved_seconds", "train_transitions", "eval_transitions"):
            agg[k] += tot[k]
    extra = results_dir / "resources" / "extra_sessions.jsonl"
    if extra.exists():  # oracle / heuristic scripts that are not training runs
        for line in extra.read_text().splitlines():
            if not line.strip():
                continue
            s = json.loads(line)
            agg = by_phase.setdefault(s.get("phase", "other"), {"runs": 0, "wall_seconds": 0.0, "cpu_seconds": 0.0,
                                                                "gpu_reserved_seconds": 0.0, "train_transitions": 0,
                                                                "eval_transitions": 0})
            for k in ("wall_seconds", "cpu_seconds", "gpu_reserved_seconds", "train_transitions", "eval_transitions"):
                agg[k] += s.get(k, 0)
    pw = results_dir / "resources" / "process_wall.jsonl"
    if pw.exists():  # scheduler-side process wall: reserved-device time is the larger of the two measurements
        for line in pw.read_text().splitlines():
            if not line.strip():
                continue
            s = json.loads(line)
            agg = by_phase.setdefault(s["phase"], {"runs": 0, "wall_seconds": 0.0, "cpu_seconds": 0.0,
                                                   "gpu_reserved_seconds": 0.0, "train_transitions": 0,
                                                   "eval_transitions": 0})
            agg["process_wall_seconds"] = agg.get("process_wall_seconds", 0.0) + s["wall_seconds"]
            if str(s["device"]).startswith("cuda"):
                agg["process_gpu_seconds"] = agg.get("process_gpu_seconds", 0.0) + s["wall_seconds"]
    for v in by_phase.values():
        v["gpu_hours"] = max(v["gpu_reserved_seconds"], v.get("process_gpu_seconds", 0.0)) / 3600.0
    # unit-test smoke runs are reported separately and not charged to the experiment budget
    budgeted = {k: v for k, v in by_phase.items() if k not in NOT_BUDGETED}
    total = {k: sum(v[k] for v in budgeted.values()) for k in
             ("wall_seconds", "cpu_seconds", "gpu_reserved_seconds", "train_transitions", "eval_transitions")}
    total["process_wall_seconds"] = sum(v.get("process_wall_seconds", 0.0) for v in budgeted.values())
    total["gpu_hours"] = sum(v["gpu_hours"] for v in budgeted.values())
    total["not_budgeted"] = {k: v for k, v in by_phase.items() if k in NOT_BUDGETED}
    return {"total": total, "by_phase": by_phase, "runs": runs}


def record_process_wall(results_dir: Path, run: PlannedRun, slot: str, device: str, phase: str, start: float,
                        end: float, state: str) -> None:
    """Whole-process wall time per launch (includes interpreter start-up and imports)."""
    p = Path(results_dir) / "resources" / "process_wall.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps({"run_id": run.spec.run_id, "phase": phase, "slot": slot, "device": device,
                            "start_unix": start, "end_unix": end, "wall_seconds": end - start, "state": state}) + "\n")


def record_extra_session(results_dir: str | Path, rec: dict) -> None:
    p = Path(results_dir) / "resources" / "extra_sessions.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(rec) + "\n")


def remaining_budget(plan: dict, led: dict, phase: str) -> dict:
    b = plan["budget"]
    tot = led["total"]
    ph = led["by_phase"].get(phase, {"gpu_hours": 0.0, "train_transitions": 0})
    return {
        "gpu_hours": float(b["gpu_hours"]) - tot["gpu_hours"],
        "phase_gpu_hours": float(b["phase_gpu_hours"].get(phase, b["gpu_hours"])) - ph.get("gpu_hours", 0.0),
        "train_transitions": int(b["train_transitions"]) - int(tot["train_transitions"]),
        "phase_train_transitions": int(b["phase_train_transitions"].get(phase, b["train_transitions"]))
        - int(ph.get("train_transitions", 0)),
        "eval_transitions": int(b["eval_transitions"]) - int(tot["eval_transitions"]),
    }


# ----------------------------------------------------------------------------
# Forecast
# ----------------------------------------------------------------------------


def forecast(runs: list[PlannedRun], throughput: dict, reserve: float, device: str) -> dict:
    """T = reserve * sum(N_train / S_measured + T_eval + T_ckpt) from pilot measurements."""
    total_s = 0.0
    missing = set()
    per_run = {}
    for r in runs:
        key = f"{r.spec.task}/{r.trainer}/{device}"
        th = throughput.get(key)
        if th is None:
            missing.add(key)
            continue
        n_eval_points = 1 + r.nominal_steps // 50_000 + 1
        s = r.nominal_steps / th["train_steps_per_sec"] + n_eval_points * th["eval_seconds_per_point"] \
            + th.get("final_eval_seconds", 0.0) + th.get("checkpoint_seconds", 0.0)
        per_run[r.spec.run_id] = s
        total_s += s
    total_s *= reserve
    gpu_h = total_s / 3600.0 if device.startswith("cuda") else 0.0
    return {"forecast_seconds": total_s, "forecast_device_hours": gpu_h, "forecast_cpu_hours": total_s / 3600.0,
            "reserve": reserve, "missing_throughput": sorted(missing), "per_run_seconds": per_run}


# ----------------------------------------------------------------------------
# Executor
# ----------------------------------------------------------------------------


@dataclass
class Worker:
    slot: str            # GPU id string or "cpu<k>"
    proc: subprocess.Popen | None = None
    run: PlannedRun | None = None
    started: float = 0.0


def launch(run: PlannedRun, slot: str, config_path: str, results_dir: Path, configs_dir: str, device: str,
           extra_manifest: dict) -> subprocess.Popen:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    if device.startswith("cuda"):
        env["CUDA_VISIBLE_DEVICES"] = slot
        run.spec.device = "cuda:0"
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
        run.spec.device = "cpu"
    run_dir = results_dir / "runs" / run.spec.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "stdout.log", "a")
    cmd = [sys.executable, "-m", "sc_rl.runner", "--config", config_path, "--spec", json.dumps(run.spec.to_dict()),
           "--results", str(results_dir), "--configs-dir", configs_dir, "--extra-manifest", json.dumps(extra_manifest)]
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)


class ExecutorLock:
    """Exclusive lock so two executor invocations can never exceed the two-worker limit together."""

    def __init__(self, results_dir: Path):
        self.path = Path(results_dir) / ".executor.lock"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __enter__(self):
        import fcntl

        self.f = open(self.path, "a+")
        try:
            fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.f.close()
            raise RuntimeError(f"another executor holds {self.path}; refusing to exceed the worker limit")
        self.f.seek(0)
        self.f.truncate()
        self.f.write(f"{os.getpid()} {time.time()}\n")
        self.f.flush()
        return self

    def __exit__(self, *exc):
        import fcntl

        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def mark_budget_censored(results_dir: Path, runs: list[PlannedRun], reason: str) -> None:
    for r in runs:
        st = run_status(results_dir, r.spec.run_id)
        if st in TERMINAL_STATES:
            continue
        d = results_dir / "runs" / r.spec.run_id
        d.mkdir(parents=True, exist_ok=True)
        write_json(d / "status.json", {"state": "budget_censored", "reason": reason, "previous_state": st,
                                       "updated_unix": time.time()})


def execute(runs: list[PlannedRun], slots: list[str], config_path: str, results_dir: str | Path, configs_dir: str,
            device: str, plan: dict, phase: str, extra_manifest: dict, log=print, poll: float = 2.0,
            per_run_seconds: dict | None = None) -> dict:
    """Run planned runs in order with at most len(slots) concurrent workers (<= 2)."""
    results_dir = Path(results_dir)
    with ExecutorLock(results_dir):
        return _execute(runs, slots, config_path, results_dir, configs_dir, device, plan, phase, extra_manifest,
                        log, poll, per_run_seconds or {})


def _execute(runs, slots, config_path, results_dir, configs_dir, device, plan, phase, extra_manifest, log, poll,
             per_run_seconds) -> dict:
    max_workers = min(len(slots), int(plan["resources"]["max_gpu_workers"]))
    reserve = float(plan["budget"]["forecast_reserve"])
    workers = [Worker(slot) for slot in slots[:max_workers]]
    queue = list(runs)
    summary = {"launched": [], "finished": {}, "stopped_for_budget": []}
    while queue or any(w.proc for w in workers):
        for w in workers:
            if w.proc is not None and w.proc.poll() is not None:
                state = run_status(results_dir, w.run.spec.run_id) or "unknown"
                summary["finished"][w.run.spec.run_id] = state
                record_process_wall(results_dir, w.run, w.slot, device, phase, w.started, time.time(), state)
                log(f"[done] {w.run.spec.run_id} -> {state} ({time.time() - w.started:.0f}s) slot={w.slot}")
                w.proc, w.run = None, None
        for w in workers:
            if w.proc is None and queue:
                r = queue[0]
                led = ledger(results_dir)
                rem = remaining_budget(plan, led, phase)
                inflight = [x.run for x in workers if x.run is not None]
                used = {x.spec.run_id: run_resource_totals(results_dir / "runs" / x.spec.run_id) for x in inflight}
                committed = sum(max(0, x.nominal_steps - used[x.spec.run_id]["train_transitions"]) for x in inflight)
                committed_ev = sum(max(0, x.expected_eval_transitions - used[x.spec.run_id]["eval_transitions"])
                                   for x in inflight)
                need = r.nominal_steps
                gpu_ok = True
                if device.startswith("cuda"):
                    fc_h = {x.spec.run_id: reserve * per_run_seconds.get(x.spec.run_id, float("inf")) / 3600.0
                            for x in inflight + [r]}
                    committed_h = sum(max(0.0, fc_h[x.spec.run_id] - used[x.spec.run_id]["gpu_reserved_seconds"]
                                          / 3600.0) for x in inflight)
                    gpu_ok = min(rem["gpu_hours"], rem["phase_gpu_hours"]) - committed_h >= fc_h[r.spec.run_id]
                if rem["train_transitions"] - committed < need or rem["phase_train_transitions"] - committed < need \
                        or rem["eval_transitions"] - committed_ev < r.expected_eval_transitions or not gpu_ok:
                    summary["stopped_for_budget"] = [x.spec.run_id for x in queue]
                    reason = f"remaining={rem} committed_train={committed} committed_eval={committed_ev} next={need}"
                    log(f"[budget] stopping, marking {len(queue)} queued runs budget_censored: {reason}")
                    mark_budget_censored(results_dir, queue, "budget exhausted before start: " + reason)
                    queue = []
                    break
                queue.pop(0)
                w.run, w.started = r, time.time()
                w.proc = launch(r, w.slot, config_path, results_dir, configs_dir, device, extra_manifest)
                summary["launched"].append(r.spec.run_id)
                log(f"[start] {r.spec.run_id} slot={w.slot} device={device}")
        time.sleep(poll)
    return summary


def runs_to_execute(runs: list[PlannedRun], results_dir: Path, retry_errors: bool) -> tuple[list, list]:
    todo, skipped = [], []
    for r in runs:
        if r.skip_reason:
            skipped.append((r, r.skip_reason))
            continue
        st = run_status(results_dir, r.spec.run_id)
        if st in TERMINAL_STATES and not (retry_errors and st == "error"):
            skipped.append((r, f"already {st}"))
            continue
        todo.append(r)
    return todo, skipped
