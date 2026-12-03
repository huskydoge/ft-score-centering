"""Control lr diagnostic (2026-12-03): TIS+GAE, critic N, c = 1, SC off/on, fresh seeds 900-909.

Hopper-v5 (lag 4, 2M) at actor lr {5e-4, 1e-3, 2e-3}; LunarLander-v3 (lag 16, 1M) at {1e-3, 4e-3}.
Uses the follow-up planner and executor unchanged; only the matrix copy in ctrl_1203/configs differs.

    python ctrl_1203/run_ctrl.py run --max-jobs 120
    python ctrl_1203/run_ctrl.py smoke          # one short Hopper and one short Lunar SC-on run
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sc_rl.followup.config import load_matrix, load_resolutions  # noqa: E402
from sc_rl.followup.schedule import execute, plan_run  # noqa: E402
from sc_rl.next_phase.lr_followup import lr_tag  # noqa: E402

HERE = Path(__file__).resolve().parent
GRID = {"hopper": (4, [5e-4, 1e-3, 2e-3]), "lunar": (16, [1e-3, 4e-3])}
METHODS = {"off": "tis_gae", "on": "tis_gae_sc"}
SEEDS = list(range(900, 910))


def plan(M, res, block, nominal=None, seeds=SEEDS, grid=GRID, arms=("off", "on")):
    runs = []
    for seed in seeds:
        for task, (lag, lrs) in grid.items():
            for lr in lrs:
                for arm in arms:
                    ov = {"tis_cap": 1.0, "aux_k": 16, "actor_lr": float(lr)}
                    r = plan_run(M, res, block, "ctrl1203", task, METHODS[arm], seed, lag, 0, nominal=nominal,
                                 overrides=ov, tag=lr_tag(lr), eval_len=res.get("eval_len"))
                    if r.skip_reason:
                        raise ValueError(f"{r.spec.run_id}: {r.skip_reason}")
                    r.extra = {"task": task, "arm": arm, "lr": lr, "seed": seed}
                    runs.append(r)
    # Hopper runs are the longest; start them first.
    runs.sort(key=lambda r: (r.spec.task != "hopper", r.spec.seed))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "smoke"])
    ap.add_argument("--max-jobs", type=int, default=120)
    a = ap.parse_args()
    if a.mode == "smoke":
        cfg, results = HERE / "configs_smoke", HERE / "results_smoke"
        M, res = load_matrix(cfg / "experiment_matrix.yaml"), load_resolutions(cfg)
        runs = plan(M, res, "ctrl1203smoke", nominal=60000, seeds=[999],
                    grid={"hopper": (4, [1e-3]), "lunar": (16, [1e-3])}, arms=("on",))
        for r in runs:
            r.spec.overrides["eval"] = {"episodes": 2, "final_episodes": 2, "det_final_episodes": 1}
    else:
        cfg, results = HERE / "configs", HERE / "results"
        M, res = load_matrix(cfg / "experiment_matrix.yaml"), load_resolutions(cfg)
        runs = plan(M, res, "ctrl1203")
    print(f"{len(runs)} runs -> {results}", flush=True)
    summary = execute(runs, M, results=results, configs_dir=cfg, extra={}, max_jobs=a.max_jobs)
    states = {}
    for st in summary["finished"].values():
        states[st] = states.get(st, 0) + 1
    print("finished:", states, "censored:", len(summary["budget_censored"]), "stopped:", summary["stopped"], flush=True)


if __name__ == "__main__":
    main()
