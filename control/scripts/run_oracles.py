#!/usr/bin/env python
"""Phase 0 / Layer A: exact mathematical checks and synthetic-oracle mechanism experiments.

1. reference/oracle_checks.py (NumPy identities and the three-action counterexample)
2. the scientific pytest suite (estimators, envs, rollouts/trainer, oracles, V-trace, PPO)
3. bandit, Gaussian and finite-MDP oracle suites -> results/oracles/<suite>/ (JSON + figures)
Writes results/oracles/oracle_gate.json; run_suite.py refuses to run training phases
unless all components passed.  CPU only; wall time is recorded in the resource ledger.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sc_rl.config import load_plan  # noqa: E402
from sc_rl.scheduler import record_extra_session  # noqa: E402
from sc_rl.utils import to_jsonable, version_info, write_json  # noqa: E402


def run_reference() -> dict:
    p = subprocess.run([sys.executable, str(ROOT / "reference" / "oracle_checks.py")], capture_output=True, text=True,
                       cwd=ROOT)
    return {"passed": p.returncode == 0, "summary": p.stdout.strip().splitlines()[-1] if p.stdout else p.stderr[-500:]}


def run_pytest(out_dir: Path, results_dir: str) -> dict:
    import shutil

    from sc_rl.scheduler import ledger

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    junit = out_dir / "pytest_junit.xml"
    base = out_dir / "pytest_tmp"
    shutil.rmtree(base, ignore_errors=True)
    t0, c0 = time.time(), time.process_time()
    p = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider", f"--junitxml={junit}",
                        f"--basetemp={base}"], capture_output=True, text=True, cwd=ROOT, env=env)
    (out_dir / "pytest_output.txt").write_text(p.stdout + "\n" + p.stderr)
    # smoke-test training runs write under the basetemp: count their transitions in the ledger, then clean up
    tot = ledger(base)["total"] if base.exists() else {"train_transitions": 0, "eval_transitions": 0}
    record_extra_session(results_dir, {"phase": "tests", "what": "pytest smoke runs", "wall_seconds": time.time() - t0,
                                       "cpu_seconds": tot.get("cpu_seconds", 0.0),
                                       "train_transitions": tot["train_transitions"],
                                       "eval_transitions": tot["eval_transitions"], "gpu_reserved_seconds": 0.0})
    shutil.rmtree(base, ignore_errors=True)
    last = [ln for ln in p.stdout.strip().splitlines() if ln.strip()]
    return {"passed": p.returncode == 0, "summary": last[-1] if last else "no output",
            "smoke_train_transitions": tot["train_transitions"]}


def run_suite(name: str, fn, out_dir: Path, cfg: dict) -> dict:
    d = out_dir / name
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        res = fn(d, cfg)
    except Exception as e:  # noqa: BLE001 - report, do not hide
        import traceback

        (d / "error.txt").write_text(traceback.format_exc())
        return {"passed": False, "summary": f"error: {e!r}", "seconds": time.time() - t0}
    write_json(d / "results.json", to_jsonable(res))
    checks = res.get("checks", {}) if isinstance(res, dict) else {}
    failed = [k for k, v in checks.items() if v is False]
    findings = res.get("findings", []) if isinstance(res, dict) else []
    write_json(d / "summary.json", {"checks": checks, "findings": findings})
    return {"passed": not failed, "failed_checks": failed, "n_checks": len(checks),
            "summary": f"{len(checks) - len(failed)}/{len(checks)} internal checks passed",
            "seconds": time.time() - t0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--skip-tests", action="store_true", help="skip the pytest component (gate then fails)")
    ap.add_argument("--only", default=None, help="comma list of suites: bandit,gaussian,mdp")
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    plan = load_plan(args.config)
    out = Path(args.results) / "oracles"
    out.mkdir(parents=True, exist_ok=True)
    t0, c0 = time.time(), time.process_time()
    comps = {"reference_numpy": run_reference()}
    print("reference:", comps["reference_numpy"], flush=True)
    if not args.skip_tests:
        comps["pytest"] = run_pytest(out, args.results)
        print("pytest:", comps["pytest"], flush=True)
    from sc_rl.oracles import bandit_suite, gaussian_suite, mdp_suite

    suites = {"bandit": (bandit_suite, plan["oracles"]["bandit"]),
              "gaussian": (gaussian_suite, plan["oracles"]["gaussian"]),
              "mdp": (mdp_suite, plan["oracles"]["finite_mdp"])}
    only = set(args.only.split(",")) if args.only else set(suites)
    for name, (fn, cfg) in suites.items():
        if name in only:
            comps[name] = run_suite(name, fn, out, {**cfg, "optimizers": plan["oracles"].get("optimizers")})
            print(f"{name}:", comps[name], flush=True)
    all_passed = all(c.get("passed") for c in comps.values()) and not args.skip_tests and only == set(suites)
    write_json(out / "oracle_gate.json", {"all_passed": all_passed, "components": comps, "versions": version_info(),
                                          "wall_seconds": time.time() - t0})
    record_extra_session(args.results, {"phase": "oracle", "what": "run_oracles", "wall_seconds": time.time() - t0,
                                        "cpu_seconds": time.process_time() - c0, "train_transitions": 0,
                                        "eval_transitions": 0, "gpu_reserved_seconds": 0.0})
    print(json.dumps({"all_passed": all_passed}))
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
