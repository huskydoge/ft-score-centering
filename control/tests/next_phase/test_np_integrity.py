"""Next-phase integrity fixes: per-launch training-code check (driver preflight + child refusal), orphan-aware
executor, clean shutdown on SIGTERM, chunked exact sign-flip, and the pre-registered Stage 1 analysis."""

from __future__ import annotations

import fcntl
import json
import math
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from sc_rl.followup import schedule as S
from sc_rl.next_phase import plan as P
from sc_rl.next_phase import stats as ST
from sc_rl.utils import read_json, write_json

from .test_np_plan import _run_next, frozen_inputs_root

ROOT = Path(__file__).resolve().parents[2]


def _f(v) -> float:
    return float(v) if isinstance(v, str) else v


@pytest.fixture(scope="module")
def M():
    return P.load_np_matrix(P.CONFIGS / "experiment_matrix.yaml")


@pytest.fixture(scope="module")
def res():
    src = read_json(P.FOLLOWUP_RESOLUTIONS)
    return {"actor_lr": src["actor_lr"], "eval_len": src["eval_len"]}


# ----------------------------------------------------------------------------
# executor: preflight, orphans, shutdown
# ----------------------------------------------------------------------------


class _Proc:
    """A fake child: poll() returns `rc` once `after` polls have passed."""

    def __init__(self, rc=0, after=0):
        self.rc, self.left, self.terminated = rc, after, False

    def poll(self):
        if self.left > 0:
            self.left -= 1
            return None
        return self.rc

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return self.rc


def _runs(M, seeds, nominal=1000):
    out = []
    for s in seeds:
        for m in ("tis_gae", "tis_gae_sc"):
            r = S.plan_run(M, {}, "np_A", "np_A", "lunar", m, s, 16, 0, nominal=nominal)
            r.max_batch, r.worst_eval = 0, 0
            out.append(r)
    return out


def _fake_launch(launched, behaviour=None):
    def launch(run, results, configs_dir, extra, runner=S.RUNNER):
        rid = run.spec.run_id
        launched.append((rid, runner))
        d = results / "runs" / rid
        d.mkdir(parents=True, exist_ok=True)
        if behaviour and rid in behaviour:
            return behaviour[rid](d)
        write_json(d / "status.json", {"state": "complete"})
        return _Proc()
    return launch


def test_executor_preflight_stops_further_launches(tmp_path, M, monkeypatch):
    launched = []
    monkeypatch.setattr(S, "launch", _fake_launch(launched))
    runs = _runs(M, [300, 301, 302])
    calls = []

    def preflight():
        calls.append(1)
        return "training code changed since freeze (a -> b)" if len(calls) > 3 else None

    out = S.execute(runs, M, tmp_path, tmp_path, max_jobs=1, poll=0.0, log=lambda *_: None, preflight=preflight,
                    runner="sc_rl.next_phase.runner")
    assert [r for r, _ in launched] == [r.spec.run_id for r in runs[:3]]
    assert all(rn == "sc_rl.next_phase.runner" for _, rn in launched)        # the runner module is passed through
    assert out["stopped"].startswith("training code changed") and len(out["finished"]) == 3


def test_executor_keeps_slot_for_a_live_orphan_and_resumes_it(tmp_path, M, monkeypatch):
    """Review finding: a runner exiting 5 (already_running: an orphan of a killed driver holds the run lock) used to
    free its slot at once, so the relaunched driver oversubscribed the machine.  Now the slot waits for the lock;
    an orphan that stops before a terminal state is relaunched (resume)."""
    runs = _runs(M, [300, 301])
    orphan = runs[0].spec.run_id
    d = tmp_path / "runs" / orphan
    d.mkdir(parents=True)
    lock = open(d / ".run.lock", "a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)                          # "the orphan" holds the lock
    write_json(d / "status.json", {"state": "running"})
    n = {"orphan": 0}

    def orphan_child(rd):
        n["orphan"] += 1
        if n["orphan"] == 1:
            return _Proc(rc=S.ALREADY_RUNNING)
        write_json(rd / "status.json", {"state": "complete"})                 # the resumed run finishes here
        return _Proc()

    launched, logs = [], []
    monkeypatch.setattr(S, "launch", _fake_launch(launched, {orphan: orphan_child}))
    order = []

    def release():
        time.sleep(0.5)
        order.append(("released", len(launched)))
        fcntl.flock(lock, fcntl.LOCK_UN)                                      # the orphan dies early (state running)
        lock.close()

    t = threading.Thread(target=release)
    t.start()
    out = S.execute(runs, M, tmp_path, tmp_path, max_jobs=1, poll=0.01, log=logs.append)
    t.join()
    ids = [r for r, _ in launched]
    assert order == [("released", 1)]                                        # nothing else launched while watched
    assert ids == [orphan, orphan] + [r.spec.run_id for r in runs[1:]]        # relaunched to resume, then the rest
    assert out["orphans_watched"] == [orphan] and out["finished"][orphan] == "complete"
    assert any("relaunching to resume" in m for m in logs)


def test_executor_orphan_that_completes_is_not_relaunched(tmp_path, M, monkeypatch):
    runs = _runs(M, [300])
    orphan = runs[0].spec.run_id
    d = tmp_path / "runs" / orphan
    d.mkdir(parents=True)
    lock = open(d / ".run.lock", "a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    launched = []
    monkeypatch.setattr(S, "launch", _fake_launch(launched, {orphan: lambda rd: _Proc(rc=S.ALREADY_RUNNING)}))

    def finish():
        time.sleep(0.3)
        write_json(d / "status.json", {"state": "complete"})
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()

    t = threading.Thread(target=finish)
    t.start()
    out = S.execute(runs, M, tmp_path, tmp_path, max_jobs=1, poll=0.01, log=lambda *_: None)
    t.join()
    assert [r for r, _ in launched] == [orphan, runs[1].spec.run_id]
    assert out["finished"][orphan] == "complete"


def test_executor_reserves_slots_for_foreign_live_runs(tmp_path, M, monkeypatch):
    """Live runs outside this invocation's plan (orphans) take slots: max_jobs is reduced by their number."""
    d = tmp_path / "runs" / "fu.np_B.hopper.tis_gae.L4.c1.N.K64.s300"
    d.mkdir(parents=True)
    lock = open(d / ".run.lock", "a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (tmp_path / "runs" / "dead").mkdir()
    (tmp_path / "runs" / "dead" / ".run.lock").touch()                         # released lock: not live
    assert S.live_elsewhere(tmp_path, set()) == [d.name]
    live, peak = set(), [0]

    def launch(run, results, configs_dir, extra, runner=S.RUNNER):
        live.add(run.spec.run_id)
        peak[0] = max(peak[0], len(live))
        rid = run.spec.run_id

        class P_:
            n = 3

            def poll(self):
                self.n -= 1
                if self.n > 0:
                    return None
                write_json(results / "runs" / rid / "status.json", {"state": "complete"})
                live.discard(rid)
                return 0

            def terminate(self):
                pass

        (results / "runs" / rid).mkdir(parents=True, exist_ok=True)
        return P_()

    monkeypatch.setattr(S, "launch", launch)
    out = S.execute(_runs(M, [300, 301]), M, tmp_path, tmp_path, max_jobs=2, poll=0.0, log=lambda *_: None)
    assert peak[0] == 1 and len(out["finished"]) == 4                         # 2 slots - 1 foreign live run
    out = S.execute(_runs(M, [302]), M, tmp_path, tmp_path, max_jobs=1, poll=0.0, log=lambda *_: None)
    assert out["launched"] == [] and out["stopped"].startswith("all slots held")
    fcntl.flock(lock, fcntl.LOCK_UN)
    lock.close()


def test_signals_exit_turns_sigterm_into_systemexit():
    RN = _run_next()
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as e:
        with RN.signals_exit():
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5)
    assert e.value.code == 128 + signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) is before                         # restored afterwards


def test_sigterm_to_the_driver_terminates_its_children(tmp_path):
    """Review finding: `kill <driver>` left its runners orphaned because `finally` does not run on SIGTERM."""
    pids = tmp_path / "pids.txt"
    script = textwrap.dedent(f"""
        import subprocess, sys, importlib.util
        sys.path.insert(0, {str(ROOT / 'src')!r})
        from sc_rl.followup import schedule as S
        from sc_rl.next_phase import plan as P
        spec = importlib.util.spec_from_file_location("rn", {str(ROOT / 'scripts' / 'next_phase' / 'run_next.py')!r})
        RN = importlib.util.module_from_spec(spec); spec.loader.exec_module(RN)
        M = P.load_np_matrix(P.CONFIGS / "experiment_matrix.yaml")
        def launch(run, results, configs_dir, extra, runner=S.RUNNER):
            p = subprocess.Popen(["sleep", "120"])
            open({str(pids)!r}, "a").write(f"{{p.pid}}\\n")
            return p
        S.launch = launch
        runs = [S.plan_run(M, {{}}, "np_A", "np_A", "lunar", m, 300, 16, 0, nominal=1000) for m in ("tis_gae", "tis_gae_sc")]
        for r in runs:
            r.max_batch, r.worst_eval = 0, 0
        with RN.signals_exit():
            S.execute(runs, M, {str(tmp_path)!r}, {str(tmp_path)!r}, max_jobs=2, poll=0.05, log=print)
    """)
    drv = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    t0 = time.time()
    while (not pids.exists() or len(pids.read_text().split()) < 2) and time.time() - t0 < 60:
        time.sleep(0.1)
    kids = [int(x) for x in pids.read_text().split()]
    assert len(kids) == 2
    drv.send_signal(signal.SIGTERM)
    rc = drv.wait(timeout=60)
    assert rc == 128 + signal.SIGTERM, drv.stdout.read().decode()
    for k in kids:                                                            # children gone (reaped by the driver)
        with pytest.raises(ProcessLookupError):
            os.kill(k, 0)


# ----------------------------------------------------------------------------
# child-side training-code check
# ----------------------------------------------------------------------------


def test_np_runner_code_problem(monkeypatch):
    from sc_rl.followup import config as C
    from sc_rl.next_phase import runner as R

    now = C.followup_code_hash()
    assert R.code_problem(None) is None and R.code_problem({"frozen_manifest": "x"}) is None
    assert R.code_problem({"frozen_code_hash": now}) is None
    monkeypatch.setattr(C, "followup_code_hash", lambda: "9a363f04c0c11318")  # an edit during confirm
    assert "differs from the frozen code hash" in R.code_problem({"frozen_code_hash": now})


def test_np_runner_child_refuses_before_training(tmp_path, M, res):
    """End to end through the executor's real launch(): the NP child refuses a run whose frozen code hash is not
    the code it would run, before any env step (status error, exit 4, no manifest)."""
    import shutil

    cfg = tmp_path / "configs"
    shutil.copytree(P.CONFIGS, cfg, ignore=shutil.ignore_patterns("gates.json", "preregistration*", "run_manifest*",
                                                                  "frozen_inputs"))
    write_json(cfg / "pilot_resolutions.json", res)
    r = S.plan_run(M, res, "np_A", "np_A", "lunar", "tis_gae", 300, 16, 0)
    extra = {"frozen_manifest": "run_manifest.json", "frozen_code_hash": "0000000000000000", "np_stage": "confirm"}
    p = S.launch(r, tmp_path / "results", cfg, extra, runner="sc_rl.next_phase.runner")
    assert p.wait(timeout=120) == 4
    d = tmp_path / "results" / "runs" / r.spec.run_id
    st = read_json(d / "status.json")
    assert st["state"] == "error" and "differs from the frozen code hash 0000000000000000" in st["message"]
    assert not (d / "manifest.json").exists() and '"state": "refused"' in (d / "stdout.log").read_text()


# ----------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------


def test_sign_flip_exact_chunked():
    from sc_rl.analysis import sign_flip_pvalue

    d = np.random.default_rng(7).normal(0.3, 1.0, size=13)
    full = ST.sign_flip_exact(d, chunk_rows=1 << 20)
    assert full == pytest.approx(sign_flip_pvalue(d))
    for ch in (1, 7, 1000, 1 << 13):
        assert ST.sign_flip_exact(d, chunk_rows=ch) == full
    with pytest.raises(ValueError):
        ST.sign_flip_exact(np.ones(25))
    s = ST.summarize([1.0, 2.0, 3.0], flips=0)                                 # CI-only contrasts: no test
    assert "sign_flip" not in s and len(s["t_ci"]) == 2


# ----------------------------------------------------------------------------
# Stage 1 analysis on synthetic run files
# ----------------------------------------------------------------------------


def _fake_run(results: Path, row: dict, y: float, state: str = "complete", code_hash: str | None = None,
              spike: float = 0.0) -> None:
    """Evals at 0, N/2 (interval, y + spike) and N (final, y): AUC = y + spike / 2; a spike of 1000 makes the run
    unstable (final improvement over J_rand < 1/2 of the best interval improvement)."""
    from sc_rl.followup.config import followup_code_hash

    d = results / "runs" / row["run_id"]
    N = row["nominal_steps"]
    write_json(d / "manifest.json", {"run": row["spec"], "config": {"nominal_steps": N},
                                     "config_hash": row["config_hash"], "code_hash": code_hash or followup_code_hash()})
    write_json(d / "status.json", {"state": state})
    ev = [{"tag": "step0", "env_steps": 0, "learner": {"undisc_return": y, "disc_return": y / 2}},
          {"tag": "interval", "env_steps": N // 2, "learner": {"undisc_return": y + spike, "disc_return": y / 2}},
          {"tag": "final", "env_steps": N, "learner": {"undisc_return": y, "disc_return": y / 2},
           "deterministic": {"undisc_return": y + 1}}]
    (d / "eval.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))


def test_stage1_analysis_synthetic(tmp_path, M, res, monkeypatch):
    from sc_rl.next_phase import analyze as AN
    from sc_rl.next_phase import freeze as F

    def fewer_flips(m):
        m["analysis"]["signflip"]["flips"] = 20000
        m["analysis"]["bootstrap_resamples"] = 2000

    roots, M2 = frozen_inputs_root(tmp_path, M, res, fewer_flips)
    assert F.freeze(M2, roots, res, log=lambda *_: None) == 0
    pre = read_json(roots.prereg)
    rows = read_json(roots.manifest)["runs"]
    cell = "lunar.tis_gae.L16.c1.N"
    by = {(r["np"]["cell"], r["np"]["arm"], r["spec"]["seed"]): r for r in rows}
    rng = np.random.default_rng(0)
    seeds = list(range(300, 320))
    d_true = {}
    for s in seeds:
        base = float(rng.normal(-50, 20))
        d_true[s] = 5.0 + float(rng.normal(0, 2))
        _fake_run(roots.results, by[(cell, "off", s)], base)
        _fake_run(roots.results, by[(cell, "on", s)], base + d_true[s], spike=1000.0 if s == 305 else 0.0)
    _fake_run(roots.results, by[(cell, "on", 320)], 0.0, state="numerical_failure")    # failed: worst rank
    _fake_run(roots.results, by[(cell, "off", 320)], -40.0)
    _fake_run(roots.results, by[(cell, "on", 321)], 10.0, code_hash="9a363f04c0c11318")  # audit-invalid
    _fake_run(roots.results, by[(cell, "off", 321)], -40.0)
    # Z cell, seeds shared with N: F2 interaction d(1,Z) - d(1,N)
    z = "lunar.tis_gae.L16.c1.Z"
    for s in seeds[:10]:
        _fake_run(roots.results, by[(z, "off", s)], -100.0)
        _fake_run(roots.results, by[(z, "on", s)], -100.0 + 25.0)
    RN = _run_next()
    common = ["--configs-root", str(roots.configs), "--results-root", str(roots.results)]
    assert RN.main(["analyze", *common]) == 2                                # the invalid run is a deviation
    out_path = tmp_path / "a.json"
    assert RN.main(["analyze", "--allow-deviation", "--out", str(out_path), *common]) == 0
    a = read_json(out_path)
    assert a["interim"] and not a["as_preregistered"]
    assert any("9a363f04c0c11318" in p for p in a["deviations"])
    assert a["audit"]["code_hash_mismatch"] == [{"run_id": by[(cell, "on", 321)]["run_id"], "code_hash": "9a363f04c0c11318"}]
    t = a["F1"]["tests"][cell]
    d_auc = {s: v + (500.0 if s == 305 else 0.0) for s, v in d_true.items()}   # the spike adds 1000 / 2 to the AUC
    assert a["F1"]["holm_size"] == 2 and t["n"] == 20
    assert t["mean"] == pytest.approx(np.mean(list(d_auc.values())))
    assert t["significant"] and t["direction"] == "positive" and t["p_holm"] >= t["p"]
    se = a["simple_effects"][cell]
    assert se["counts"]["on"]["failed"] == 1 and se["counts"]["on"]["audit_invalid"] == 1
    assert se["counts"]["on"]["complete_valid"] == 20 and se["counts"]["off"]["complete_valid"] == 22
    assert se["sensitivity_worst_rank"]["n"] == 21 and se["sensitivity_worst_rank"]["failed_a"] == 1
    assert se["secondary"]["unstable_rate"]["on"]["rate"] == pytest.approx(1 / 20)
    assert se["secondary"]["det_final_return"]["mean"] == pytest.approx(np.mean(list(d_true.values())))
    assert se["secondary"]["final_return"]["n"] == 20 and "sign_flip" not in se["secondary"]["final_return"]
    assert a["F1"]["tests"]["hopper.tis_gae.L4.c1.N"]["n"] == 0                # no data: p = 1 inside Holm
    assert math.isnan(_f(a["F1"]["tests"]["hopper.tis_gae.L4.c1.N"]["p_holm"]))
    assert t["p_holm"] == pytest.approx(min(1.0, 2 * t["p"]))                  # family size stays 2
    it = a["F2"]["tests"][f"d({z}) - d({cell})"]
    assert it["n"] == 10 and it["mean"] == pytest.approx(25.0 - np.mean([d_auc[s] for s in seeds[:10]]))
    assert a["dose_response"]["status"].startswith("pending")
    prac = {p["contrast"]: p for p in a["practical"]}
    zp = prac[f"{z}[on] - {cell}[off]"]["primary"]
    assert "sign_flip" not in zp and zp["n"] == 10                             # CI only
    # dose-response from a manifest-mode drift file with the frozen provenance
    cells = {c["cell"]: {"off": {"x_signed_sqrt_S": 0.1 * i, "S": 0.01 * i * i, "n_checkpoints": 20,
                                 "noise_var_ratio_sc_over_base": 0.9}, "on": {}} for i, c in enumerate(pre["cells"])}
    dr = pre["endpoints"]["dose_response"]
    drift = {"mode": "manifest", "names": dr["checkpoints"], "seeds_per_cell": dr["seeds_per_cell"],
             "analysis_code": F.analysis_code_hashes(), "cells": cells}
    assert AN.drift_provenance_problems(drift, pre) == []
    assert AN.drift_provenance_problems({**drift, "mode": "glob"}, pre)
    write_json(roots.results / "diagnostics" / "drift_cells.json", drift)
    assert RN.main(["analyze", "--allow-deviation", "--out", str(out_path), *common]) == 0
    dose = read_json(out_path)["dose_response"]
    assert dose["status"] == "ok" and dose["spearman_x_abs_y"]["n"] == 2       # the two cells with data
    # analysis code edited after the freeze -> deviation
    monkeypatch.setattr(F, "analysis_code_hashes", lambda: {**pre["analysis_code"], "next_phase/stats.py": "x"})
    ch = F.analysis_code_changes(pre)
    assert ch == ["next_phase/stats.py"]
