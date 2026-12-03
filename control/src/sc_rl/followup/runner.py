"""Run one follow-up training run in this process (used by the follow-up executor)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from ..utils import read_json, sha256_obj, write_json


def trainer_for(spec):
    if spec.task == "frozenlake":
        from .fl_trainer import FrozenLakeTrainer

        return FrozenLakeTrainer
    from .trainer import FollowupTrainer

    return FollowupTrainer


def config_of(spec, matrix: dict, resolutions: dict) -> dict:
    if spec.task == "frozenlake":
        from .fl_trainer import resolve_fl_config

        return resolve_fl_config(matrix, spec)
    from .config import resolve_config

    return resolve_config(matrix, spec, resolutions)


def frozen_problem(spec, matrix: dict, resolutions: dict, extra: dict | None, configs_dir: Path) -> str | None:
    """Re-check at process start that the run is in its frozen manifest with the same config hash."""
    if not extra or not extra.get("frozen_manifest"):
        return None
    f = configs_dir / extra["frozen_manifest"]
    if not f.exists():
        return f"frozen manifest {f} missing"
    h = sha256_obj(config_of(spec, matrix, resolutions))
    for m in read_json(f)["runs"]:
        if m["run_id"] == spec.run_id:
            return None if m["config_hash"] == h else "run config hash differs from the frozen manifest"
    return "run id not present in the frozen manifest"


def main(argv=None) -> int:
    from .config import CONFIGS, FURunSpec, load_matrix, load_resolutions

    ap = argparse.ArgumentParser(description="Run one follow-up run from a JSON FURunSpec.")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--results", default="results/followup")
    ap.add_argument("--configs-dir", default=str(CONFIGS))
    ap.add_argument("--extra-manifest", default=None)
    args = ap.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    spec = FURunSpec(**json.loads(args.spec))
    matrix = load_matrix(Path(args.configs_dir) / "experiment_matrix.yaml")
    res = load_resolutions(args.configs_dir)
    extra = json.loads(args.extra_manifest) if args.extra_manifest else None
    problem = frozen_problem(spec, matrix, res, extra, Path(args.configs_dir))
    if problem:
        d = Path(args.results) / "runs" / spec.run_id
        d.mkdir(parents=True, exist_ok=True)
        write_json(d / "status.json", {"state": "error", "message": f"refused to start: {problem}"})
        print(json.dumps({"run_id": spec.run_id, "state": "refused", "reason": problem}))
        return 4
    import fcntl

    d = Path(args.results) / "runs" / spec.run_id
    d.mkdir(parents=True, exist_ok=True)
    lock = open(d / ".run.lock", "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)        # one live process per run id, even if a driver died
    except BlockingIOError:
        print(json.dumps({"run_id": spec.run_id, "state": "already_running"}))
        return 5
    state = trainer_for(spec)(spec, matrix, args.results, res, extra).run()
    print(json.dumps({"run_id": spec.run_id, "state": state}))
    return 0 if state == "complete" else 3


if __name__ == "__main__":
    sys.exit(main())
