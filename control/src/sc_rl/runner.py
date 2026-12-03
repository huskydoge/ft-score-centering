"""Run a single training run in this process (used by run_suite workers and pilot)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .utils import write_json


def trainer_class(trainer: str):
    if trainer == "mc":
        from .train_mc import MCTrainer

        return MCTrainer
    if trainer == "ppo":
        from .train_ppo import PPOTrainer

        return PPOTrainer
    if trainer == "vtrace":
        from .train_vtrace import VTraceTrainer

        return VTraceTrainer
    raise ValueError(trainer)


def run_single(spec, plan: dict, results_dir: str | Path, extra_manifest: dict | None = None,
               stop_after_rounds: int | None = None) -> str:
    cls = trainer_class(plan["methods"][spec.method]["trainer"])
    tr = cls(spec, plan, results_dir, extra_manifest=extra_manifest)
    return tr.run(stop_after_rounds=stop_after_rounds)


def frozen_mismatch(plan: dict, spec, extra: dict | None, configs_dir: Path) -> str | None:
    """Re-verify, at process start, that the config on disk is still the frozen one (it may change mid-suite)."""
    from .config import plan_hash
    from .harness import resolve_run_config
    from .utils import read_json, sha256_obj

    if not extra or not extra.get("plan_hash"):
        return None  # pilot/dev runs are not tied to a frozen plan
    if plan_hash(plan) != extra["plan_hash"]:
        return "resolved experiment plan on disk differs from the frozen plan hash"
    cfg_hash = sha256_obj(resolve_run_config(plan, spec))
    for name in (("run_manifest_transfer.json",) if spec.phase == "transfer" else ("run_manifest.json",)):
        f = configs_dir / name
        if f.exists():
            for m in read_json(f)["runs"]:
                if m["run_id"] == spec.run_id:
                    return None if m["config_hash"] == cfg_hash else "run config hash differs from the frozen manifest"
    return "run id not present in any frozen run manifest"


def main(argv=None) -> int:
    from .config import load_resolved
    from .harness import RunSpec

    ap = argparse.ArgumentParser(description="Run one training run from a JSON RunSpec.")
    ap.add_argument("--config", required=True, help="experiment_plan.yaml")
    ap.add_argument("--spec", required=True, help="JSON-encoded RunSpec")
    ap.add_argument("--results", default="results")
    ap.add_argument("--configs-dir", default="configs")
    ap.add_argument("--extra-manifest", default=None, help="JSON object merged into manifest.json")
    args = ap.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    spec = RunSpec(**json.loads(args.spec))
    _, plan, _ = load_resolved(args.config, args.configs_dir,
                               include_transfer=spec.phase in ("transfer", "pilot_transfer"))
    extra = json.loads(args.extra_manifest) if args.extra_manifest else None
    problem = frozen_mismatch(plan, spec, extra, Path(args.configs_dir))
    if problem:
        run_dir = Path(args.results) / "runs" / spec.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json(run_dir / "status.json", {"state": "error", "message": f"refused to start: {problem}"})
        print(json.dumps({"run_id": spec.run_id, "state": "refused", "reason": problem}))
        return 4
    state = run_single(spec, plan, args.results, extra)
    print(json.dumps({"run_id": spec.run_id, "state": state}))
    return 0 if state == "complete" else 3


if __name__ == "__main__":
    sys.exit(main())
