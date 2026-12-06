"""Follow-up run planning, ledger, budget guards and the two-job executor.

Budget (FOLLOWUP_PROPOSAL.md section 8): a run starts only if, with every in-flight run's remaining worst case
committed, (a) its block still has room for its nominal steps, (b) the overshoot reserve can absorb its maximum
batch overshoot, (c) the global 150M training cap holds with that overshoot, (d) the 30M evaluation/diagnostic cap
holds with its expected evaluation cost x reserve, and (e) reserved GPU hours stay below the cap.  Calibration
steps are training steps.  The ledger sums every session under results/followup (pilots, failures, re-runs).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..harness import run_resource_totals
from ..scheduler import ExecutorLock, ledger
from ..utils import read_json, sha256_obj, write_json
from .config import RESULTS, FURunSpec, make_run_id, max_batch_transitions
from .runner import config_of

TERMINAL = ("complete", "numerical_failure", "error", "budget_censored")


@dataclass
class Planned:
    spec: FURunSpec
    budget_block: str
    priority: int
    nominal: int
    max_batch: int
    expected_eval: int
    config_hash: str
    skip_reason: str | None = None
    extra: dict = field(default_factory=dict)
    worst_eval: int = 0

    def to_dict(self) -> dict:
        return {"run_id": self.spec.run_id, "spec": self.spec.to_dict(), "budget_block": self.budget_block,
                "priority": self.priority, "nominal_steps": self.nominal, "max_batch": self.max_batch,
                "expected_eval_transitions": self.expected_eval, "worst_eval_transitions": self.worst_eval,
                "config_hash": self.config_hash, "skip_reason": self.skip_reason}


def expected_eval(matrix: dict, task: str, mean_eval_len: float | None = None, ev: dict | None = None) -> int:
    if task == "frozenlake":
        return 12 * int(matrix["frozenlake"]["eval"]["sampled_episodes"]) * 40
    t = matrix["tasks"][task]
    L = float(mean_eval_len if mean_eval_len is not None else t["horizon"] / 2)
    ev = ev or t["eval"]
    return int(L * (11 * int(ev["episodes"]) + int(ev["final_episodes"]) + int(ev["det_final_episodes"])))


def plan_run(matrix: dict, resolutions: dict, block: str, budget_block: str, task: str, method: str, seed: int,
             lag: int, priority: int, nominal: int | None = None, overrides: dict | None = None, tag: str = "",
             eval_len: dict | None = None) -> Planned:
    rid = make_run_id(block, task, method, seed, lag, tag)
    spec = FURunSpec(rid, budget_block, block, task, method, int(seed), int(lag), nominal, dict(overrides or {}))
    reason = None
    try:
        cfg = config_of(spec, matrix, resolutions)
        h = sha256_obj(cfg)
        N = int(cfg["nominal_steps"])
        mb = (int(matrix["frozenlake"]["groups"]) * int(matrix["frozenlake"]["group_size"])
              * int(matrix["frozenlake"]["horizon"])) if task == "frozenlake" else max_batch_transitions(cfg)
    except ValueError as e:
        h, N, mb, reason = "", int(nominal or 0), 0, str(e)
    ev = (overrides or {}).get("eval")
    H = int(matrix["frozenlake"]["horizon"]) if task == "frozenlake" else int(matrix["tasks"][task]["horizon"])
    return Planned(spec, budget_block, priority, N, mb, expected_eval(matrix, task, (eval_len or {}).get(task), ev), h,
                   reason, worst_eval=expected_eval(matrix, task, H, ev))


def status(results: Path, run_id: str) -> str | None:
    p = Path(results) / "runs" / run_id / "status.json"
    return read_json(p)["state"] if p.exists() else None


def block_usage(results: Path) -> dict:
    """Per budget block: actual train steps, nominal-equivalent steps, overshoot, eval steps (all sessions)."""
    out: dict[str, dict] = {}
    rd = Path(results) / "runs"
    if not rd.exists():
        return out
    for d in sorted(rd.iterdir()):
        man = d / "manifest.json"
        if not man.exists():
            continue
        m = read_json(man)
        blk = m["run"]["phase"]
        nom = int(m["config"]["nominal_steps"])
        tot = run_resource_totals(d)
        u = out.setdefault(blk, {"runs": 0, "train": 0, "nominal_equiv": 0, "overshoot": 0, "eval": 0,
                                 "wall_seconds": 0.0, "cpu_seconds": 0.0, "gpu_reserved_seconds": 0.0})
        u["runs"] += 1
        u["train"] += tot["train_transitions"]
        u["nominal_equiv"] += min(tot["train_transitions"], nom)
        u["overshoot"] += max(0, tot["train_transitions"] - nom)
        u["eval"] += tot["eval_transitions"]
        for k in ("wall_seconds", "cpu_seconds", "gpu_reserved_seconds"):
            u[k] += tot[k]
    return out


def extra_usage(results: Path) -> dict:
    """Non-run sessions (DP Monte Carlo checks, random-policy references, diagnostics) by block."""
    out: dict[str, dict] = {}
    p = Path(results) / "resources" / "extra_sessions.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                s = json.loads(line)
                u = out.setdefault(s.get("phase", "other"), {"train": 0, "eval": 0, "wall_seconds": 0.0,
                                                             "cpu_seconds": 0.0})
                u["train"] += int(s.get("train_transitions", 0))
                u["eval"] += int(s.get("eval_transitions", 0))
                u["wall_seconds"] += float(s.get("wall_seconds", 0.0))
                u["cpu_seconds"] += float(s.get("cpu_seconds", 0.0))
    return out


def budget_state(matrix: dict, results: Path) -> dict:
    bu, ex = block_usage(results), extra_usage(results)
    led = ledger(results)
    train = sum(u["train"] for u in bu.values()) + sum(u["train"] for u in ex.values())
    evals = sum(u["eval"] for u in bu.values()) + sum(u["eval"] for u in ex.values())
    return {"blocks": bu, "extra": ex, "train_total": train, "eval_total": evals,
            "overshoot_total": sum(u["overshoot"] for u in bu.values()),
            "gpu_hours": led["total"]["gpu_hours"], "caps": matrix["budget"]}


# next phase (configs/next_phase, sc_rl.next_phase): SC-off / SC-on arms of a (cell, seed) share every override
PAIRED_BLOCKS = ("main", "vtrace_sc", "fl_stale", "supp_main", "supp_fetch", "supp_vtrace",
                 "np_A", "np_B", "np_C", "np_V", "np_lr")


def apply_budget_override(matrix: dict, configs_dir: Path | None = None) -> dict:
    """Caps raised by the user's instruction of 2026-11-02 ("预算无所谓"), from configs/followup/budget_override.json.

    The matrix file itself is never edited (its sha256 is part of the freezes); accounting is unchanged and the
    report shows usage against both the original and the raised caps."""
    import copy

    from .config import CONFIGS

    f = Path(configs_dir or CONFIGS) / "budget_override.json"
    if not f.exists():
        return matrix
    o = read_json(f)
    m = copy.deepcopy(matrix)
    m["budget"]["original_caps"] = copy.deepcopy(matrix["budget"])
    for k, v in o["caps"].items():
        if k == "blocks":
            m["budget"]["blocks"].update(v)
        else:
            m["budget"][k] = v
    m["budget"]["override"] = {k: o[k] for k in ("date", "user_instruction", "file") if k in o} | {"file": str(f)}
    return m


def _need(matrix: dict, results: Path, x: Planned) -> dict:
    """Remaining worst-case commitment of a run, given what its earlier sessions already used (resume-aware).

    A resumed run redoes at most the rounds since its last checkpoint, bounded by checkpoint_every_rounds x
    max_batch; that redo and the final-batch overshoot are charged to the overshoot reserve.
    """
    u = run_resource_totals(Path(results) / "runs" / x.spec.run_id)
    used_tr, used_ev = int(u["train_transitions"]), int(u["eval_transitions"])
    every = int(matrix["defaults"].get("checkpoint_every_rounds", 10))
    redo = min(used_tr, every * x.max_batch) if used_tr > 0 else 0
    res = float(matrix["budget"]["forecast_reserve"])
    worst = x.worst_eval or int(res * x.expected_eval)           # every eval episode at the horizon
    return {"block": max(0, x.nominal - min(used_tr, x.nominal)), "over": x.max_batch + redo,
            "train": max(0, x.nominal + x.max_batch + redo - used_tr),
            "eval": max(0, worst - used_ev)}


def check_budget(matrix: dict, results: Path, cands, inflight: list[Planned]) -> str | None:
    """Admit `cands` (one run, or both members of a pair) only if all of them fit with every in-flight run's
    remaining worst case committed.  in-flight includes admitted-but-not-yet-launched pair partners."""
    cands = cands if isinstance(cands, list) else [cands]
    b = matrix["budget"]
    st = budget_state(matrix, results)
    nin = [_need(matrix, results, x) for x in inflight]
    nca = [_need(matrix, results, x) for x in cands]
    for blk in sorted({x.budget_block for x in cands}):
        used = st["blocks"].get(blk, {}).get("nominal_equiv", 0) + st["extra"].get(blk, {"train": 0})["train"]
        com = sum(n["block"] for x, n in zip(inflight, nin) if x.budget_block == blk)
        nxt = sum(n["block"] for x, n in zip(cands, nca) if x.budget_block == blk)
        cap = int(b["blocks"][blk])
        if used + com + nxt > cap:
            return f"block {blk}: used {used} + committed {com} + next {nxt} > cap {cap}"
    over = st["overshoot_total"] + sum(n["over"] for n in nin) + sum(n["over"] for n in nca)
    if over > int(b["blocks"]["reserve"]):
        return f"overshoot reserve: {over} > {b['blocks']['reserve']}"
    tot = st["train_total"] + sum(n["train"] for n in nin) + sum(n["train"] for n in nca)
    if tot > int(b["train_transitions"]):
        return f"global train cap: {tot} > {b['train_transitions']}"
    ev = st["eval_total"] + sum(n["eval"] for n in nin) + sum(n["eval"] for n in nca)
    if ev > int(b["eval_transitions"]):
        return f"global eval/diagnostic cap: {ev} > {b['eval_transitions']}"
    if st["gpu_hours"] > float(b["gpu_hours"]):
        return f"gpu hours {st['gpu_hours']:.2f} > cap"
    return None


def pair_key(r: Planned):
    if r.spec.block not in PAIRED_BLOCKS:
        return ("single", r.spec.run_id)
    return (r.spec.block, r.spec.task, r.spec.seed, r.spec.lag, json.dumps(r.spec.overrides, sort_keys=True))


def record_process_wall(results: Path, run: Planned, slot: str, start: float, end: float, state: str) -> None:
    p = Path(results) / "resources" / "process_wall.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps({"run_id": run.spec.run_id, "phase": run.budget_block, "slot": slot, "device": "cpu",
                            "start_unix": start, "end_unix": end, "wall_seconds": end - start, "state": state}) + "\n")


def record_extra(results: Path, rec: dict) -> None:
    p = Path(results) / "resources" / "extra_sessions.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(rec) + "\n")


RUNNER = "sc_rl.followup.runner"
ALREADY_RUNNING = 5                          # runner exit code: another live process holds the run's .run.lock


def launch(run: Planned, results: Path, configs_dir: Path, extra: dict, runner: str = RUNNER) -> subprocess.Popen:
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "CUDA_VISIBLE_DEVICES": ""})
    src = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    d = results / "runs" / run.spec.run_id
    d.mkdir(parents=True, exist_ok=True)
    log = open(d / "stdout.log", "a")
    cmd = [sys.executable, "-m", runner, "--spec", json.dumps(run.spec.to_dict()),
           "--results", str(results), "--configs-dir", str(configs_dir), "--extra-manifest", json.dumps(extra)]
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)


class OrphanWatch:
    """Stands in for a child that exited ALREADY_RUNNING: the run is live in a process this executor did not
    start (typically the orphan of a driver killed without terminating its children).  The slot stays occupied,
    and the run's remaining worst case stays committed in the budget check, until that process releases the run's
    .run.lock; only then is the slot freed (and a run that stopped before a terminal state relaunched to resume).
    Probing the lock is safe: under the ExecutorLock no other executor can be starting this run id."""

    def __init__(self, lock_path: Path):
        self.path, self.returncode = Path(lock_path), None

    def poll(self):
        import fcntl

        if self.returncode is None:
            with open(self.path, "a+") as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return None
                fcntl.flock(f, fcntl.LOCK_UN)
            self.returncode = 0
        return self.returncode

    def terminate(self):            # not our child: never signalled by this executor
        pass

    def kill(self):
        pass

    def wait(self, timeout=None):
        return self.returncode


def to_execute(runs: list[Planned], results: Path, retry_errors: bool = False,
               retry_censored: bool = False) -> tuple[list, list]:
    todo, skipped = [], []
    for r in runs:
        if r.skip_reason:
            skipped.append((r, r.skip_reason))
            continue
        st = status(results, r.spec.run_id)
        never_started = not any((Path(results) / "runs" / r.spec.run_id / "resources").glob("session_*.json"))
        if st == "budget_censored" and retry_censored and never_started:
            todo.append(r)
            continue
        if st in TERMINAL and not (retry_errors and st == "error"):
            skipped.append((r, f"already {st}"))
            continue
        todo.append(r)
    return todo, skipped


def _censor(results: Path, runs: list[Planned], why: str) -> None:
    for x in runs:
        d = results / "runs" / x.spec.run_id
        d.mkdir(parents=True, exist_ok=True)
        if status(results, x.spec.run_id) not in TERMINAL:
            write_json(d / "status.json", {"state": "budget_censored", "reason": why, "updated_unix": time.time()})


def live_elsewhere(results: Path, exclude: set[str]) -> list[str]:
    """Run ids under `results` whose .run.lock is held by a live process (orphans of a driver that died without
    terminating its children), other than `exclude`.  Probing is safe under the ExecutorLock (see OrphanWatch)."""
    import fcntl

    out = []
    for lk in sorted((Path(results) / "runs").glob("*/.run.lock")):
        if lk.parent.name in exclude:
            continue
        with open(lk, "a+") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                out.append(lk.parent.name)
                continue
            fcntl.flock(f, fcntl.LOCK_UN)
    return out


def _stop_children(slots: list[dict], grace: float = 30.0) -> None:
    """SIGTERM every live child, wait up to `grace` s for all of them (so their run locks are released before the
    driver exits), then SIGKILL stragglers.  OrphanWatch slots are not our children and are left alone."""
    live = [s["proc"] for s in slots if s["proc"] is not None and s["proc"].poll() is None]
    for p in live:
        p.terminate()
    end = time.time() + grace
    for p in live:
        try:
            p.wait(timeout=max(0.0, end - time.time()))
        except subprocess.TimeoutExpired:
            p.kill()


def execute(runs: list[Planned], matrix: dict, results: Path = RESULTS, configs_dir: Path | None = None,
            extra: dict | None = None, max_jobs: int = 2, log=print, poll: float = 2.0, runner: str | None = None,
            preflight=None) -> dict:
    """At most `max_jobs` concurrent runs.  Pairs (same block/task/seed/lag in a paired block) are admitted
    atomically: the partner's cost is reserved when the first member starts, so a budget stop can never leave a
    started pair half-run.  A group that does not fit with nothing else committed is censored; later groups are
    still considered (order is by priority and seed, never by outcome).

    runner: child module (default sc_rl.followup.runner).  preflight: optional callable returning None or a reason,
    called before every launch; a reason stops all further launches (in-flight runs finish) and is returned as
    summary["stopped"].  A child that exits ALREADY_RUNNING keeps its slot as an OrphanWatch (see there).  Children
    are terminated, and waited for, whenever the driver leaves this function (exceptions, KeyboardInterrupt, and
    SystemExit -- callers that must survive SIGTERM / SIGHUP turn them into SystemExit, see
    scripts/next_phase/run_next.py)."""
    import functools

    from .config import CONFIGS

    start = launch if runner is None else functools.partial(launch, runner=runner)
    results, configs_dir = Path(results), Path(configs_dir or CONFIGS)
    max_jobs = min(int(max_jobs), int(matrix["resources"]["max_concurrent_jobs"]))
    groups: list[list[Planned]] = []
    for r in runs:
        if groups and pair_key(groups[-1][0]) == pair_key(r) and pair_key(r)[0] != "single":
            groups[-1].append(r)
        else:
            groups.append([r])
    with ExecutorLock(results):
        foreign = live_elsewhere(results, {r.spec.run_id for r in runs})
        if foreign:                       # live runs this invocation does not manage still use the machine's cores
            log(f"[orphan] {len(foreign)} runs live in other processes and not in this plan (e.g. {foreign[:2]}): "
                f"{max(0, max_jobs - len(foreign))} of {max_jobs} slots used")
            max_jobs -= len(foreign)
            if max_jobs <= 0:
                return {"launched": [], "finished": {}, "budget_censored": [], "orphans_watched": [],
                        "stopped": f"all slots held by {len(foreign)} live runs in other processes"}
        slots = [{"slot": f"cpu{i}", "proc": None, "run": None, "t": 0.0} for i in range(max_jobs)]
        reserved: list[Planned] = []          # admitted pair members waiting for a slot
        summary = {"launched": [], "finished": {}, "budget_censored": [], "orphans_watched": [], "stopped": None}
        try:
            while ((groups or reserved) and not summary["stopped"]) or any(s["proc"] for s in slots):
                for s in slots:
                    rc = s["proc"].poll() if s["proc"] is not None else None
                    if rc is None:
                        continue
                    rid = s["run"].spec.run_id
                    if rc == ALREADY_RUNNING and not isinstance(s["proc"], OrphanWatch):
                        s["proc"] = OrphanWatch(results / "runs" / rid / ".run.lock")
                        summary["orphans_watched"].append(rid)
                        log(f"[orphan] {rid} is live in another process; slot {s['slot']} waits for it")
                        continue
                    st = status(results, rid) or "unknown"
                    orphan = isinstance(s["proc"], OrphanWatch)
                    summary["finished"][rid] = st
                    record_process_wall(results, s["run"], s["slot"], s["t"], time.time(),
                                        f"{st} (watched orphan)" if orphan else st)
                    log(f"[done] {rid} -> {st} ({time.time() - s['t']:.0f}s)" + (" [orphan]" if orphan else ""))
                    if orphan and st not in TERMINAL:   # the orphan stopped early: resume it here, before new groups
                        reserved.insert(0, s["run"])
                        log(f"[orphan] {rid} ended in state {st}; relaunching to resume")
                    s["proc"], s["run"] = None, None
                for s in slots:
                    if s["proc"] is not None or summary["stopped"]:
                        continue
                    if not reserved and groups:
                        g = groups[0]
                        inflight = [x["run"] for x in slots if x["run"] is not None]
                        why = check_budget(matrix, results, g, inflight)
                        if why:
                            if inflight:
                                break  # wait: in-flight runs may finish below their worst case
                            log(f"[budget] censoring {[x.spec.run_id for x in g]}: {why}")
                            _censor(results, g, why)
                            summary["budget_censored"] += [x.spec.run_id for x in g]
                            groups.pop(0)
                            continue
                        reserved = list(groups.pop(0))
                    if reserved:
                        if preflight is not None and (why := preflight()):
                            summary["stopped"] = why
                            log(f"[stop] no further launches ({len(reserved)} admitted + {len(groups)} queued groups "
                                f"left): {why}")
                            break
                        r = reserved.pop(0)
                        prior = status(results, r.spec.run_id)
                        if retry := (prior in ("error", "budget_censored")):
                            write_json(results / "runs" / r.spec.run_id / "status.json",
                                       {"state": "retry_pending", "updated_unix": time.time()})
                        s["run"], s["t"] = r, time.time()
                        s["proc"] = start(r, results, configs_dir, extra or {})
                        summary["launched"].append(r.spec.run_id)
                        log(f"[start] {r.spec.run_id} slot={s['slot']}" + (f" (retry after {prior})" if retry else ""))
                time.sleep(poll)
        finally:
            _stop_children(slots)
        return summary
