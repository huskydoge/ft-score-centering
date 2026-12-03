#!/usr/bin/env python
"""Pre-registered exploratory paired ablation: does a critic that tracks the return scale faster remove SC's gain?

Motivation (from the frozen core results): on QueueSwitch the critic starts at 0 while returns are about
-20..-40, so the early baseline residual is large (explained variance ~ -2) and stale PG collapses through the
(V^q - b) m_w drift that SC removes. PROPOSAL 1 predicts SC is nearly redundant with an accurate
state-conditioned critic. This ablation changes only `return_scale` (rewards divided by 20 for the critic and the
advantage, identical for all four actors), so the critic reaches the return scale ~20x sooner; everything else is
the frozen core configuration. 5 seeds -> exploratory (min two-sided sign-flip p = 0.0625).

  --freeze   write configs/preregistration_ablation.json (+ .sha256) before any run
  --dry-run  list runs and budget
  (default)  execute through the shared two-worker executor (phase 'ablation'); completed runs are reused
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sc_rl.config import load_resolved, plan_hash  # noqa: E402
from sc_rl.harness import RunSpec, make_run_id, resolve_run_config  # noqa: E402
from sc_rl.scheduler import (PlannedRun, execute, expected_eval_transitions, ledger, remaining_budget,  # noqa: E402
                             run_status)
from sc_rl.utils import read_json, sha256_file, sha256_obj, version_info, write_json  # noqa: E402

ABLATIONS = {
    # registered 18:05 after the core results were seen (post-hoc design, frozen before its own runs)
    "critic_scale": {"task": "queue_switch", "methods": ("tis", "tis_sc", "pg", "sc"), "tag": "rs20",
                     "overrides": {"return_scale": 20.0}, "prereg": "preregistration_ablation.json"},
    # registered after the claim-verification diagnostic (critic output bias -18 stopped Reacher TIS collapse in
    # 50-60 rounds); removes the initial baseline residual without changing the return scale or gradient clipping
    "critic_init": {"task": "reacher", "methods": ("tis", "tis_sc"), "tag": "cbinit",
                    "overrides": {"critic_bias_init": "first_batch_mean"},
                    "prereg": "preregistration_ablation_critic_init.json"},
}


def planned(plan: dict, block: str) -> list[PlannedRun]:
    a = ABLATIONS[block]
    task = a["task"]
    lag = int(plan["lags"]["high"][task])
    out = []
    for si, seed in enumerate(plan["seeds"]["confirm5"]):
        for mi, m in enumerate(a["methods"]):
            rid = make_run_id("ablation", block, task, m, seed, lag, None, a["tag"])
            spec = RunSpec(run_id=rid, phase="ablation", block=block, task=task, method=m, seed=seed, lag=lag,
                           overrides=dict(a["overrides"]))
            cfg = resolve_run_config(plan, spec)
            nom = int(cfg["rounds"]) * int(cfg["batch_transitions_max"])
            out.append(PlannedRun(spec=spec, priority=0, order=(si, mi), nominal_steps=nom, trainer="mc",
                                  config_hash=sha256_obj(cfg),
                                  expected_eval_transitions=expected_eval_transitions(plan, task, nom, True),
                                  auc_endpoint=int(cfg["auc_endpoint"])))
    return out


BLOCK_TEXT = {
    "critic_scale": {
        "questions": ["paired SC - PG and TIS SC - TIS discounted AUC within the ablation",
                      "descriptive comparison with the same seeds in core blocks (return_scale 1)"],
        "predictions": ["early critic explained variance higher and |mean advantage| smaller than core",
                        "stale PG no longer collapses (late entropy > 0.1) and SC - PG shrinks vs core",
                        "TIS SC - TIS stays near zero"],
        "confound": "return_scale also shrinks the raw actor gradient 20x, so the 0.5 grad-norm clip is inactive; "
                    "Adam's update is scale invariant otherwise"},
    "critic_init": {
        "motivation": "claim verification found that initialising the critic output bias near the return scale "
                      "(-18, -9 or -4) stopped Reacher TIS L=16 from collapsing in 50-60-round diagnostics; this "
                      "block tests it at full budget with a pre-specified, data-derived rule",
        "questions": ["paired TIS SC - TIS discounted AUC within the ablation",
                      "descriptive comparison with the same seeds in the core primary block"],
        "predictions": ["round-0 mean advantage ~ 0 (by construction) and early explained variance higher than core",
                        "TIS no longer collapses (AUC well above random, no degradation events) on most seeds",
                        "TIS SC - TIS much smaller than the core primary effect (+52.6)"],
        "confound": "none in the gradient scale or clipping; the critic still fits the same MC targets afterwards"},
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--configs-dir", default="configs")
    ap.add_argument("--gpus", default="0,1", help="two worker slots (CPU learner, as frozen)")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--block", default="critic_scale", choices=sorted(ABLATIONS))
    args = ap.parse_args()
    _, plan, _ = load_resolved(args.config, args.configs_dir)
    runs = planned(plan, args.block)
    A = ABLATIONS[args.block]
    cfg_dir = Path(args.configs_dir)
    pr_path = cfg_dir / A["prereg"]
    if args.freeze:
        if pr_path.exists():
            print("ablation already pre-registered; refusing to overwrite")
            return 1
        pr = {"created_unix": time.time(), "block": args.block, "task": A["task"], "lag": runs[0].spec.lag,
              "methods": list(A["methods"]), "seeds": plan["seeds"]["confirm5"], "change": dict(A["overrides"]),
              "core_plan_hash": plan_hash(plan),
              "core_preregistration_sha256": (cfg_dir / "preregistration.sha256").read_text().split()[0],
              "status": "exploratory (5 seeds), designed after the core results were seen",
              **BLOCK_TEXT[args.block],
              "metric": "discounted AUC to the frozen endpoint (same eval seeds as core)",
              "runs": [r.to_dict() for r in runs], "versions": version_info()}
        write_json(pr_path, pr)
        pr_path.with_suffix(".sha256").write_text(f"{sha256_file(pr_path)}  {pr_path.name}\n")
        print(f"pre-registered {len(runs)} ablation runs")
        return 0
    if not pr_path.exists():
        print("not pre-registered: run --freeze first")
        return 1
    if pr_path.with_suffix(".sha256").read_text().split()[0] != sha256_file(pr_path):
        print("preregistration_ablation.json hash mismatch")
        return 1
    frozen = {r["run_id"]: r["config_hash"] for r in read_json(pr_path)["runs"]}
    bad = [r.spec.run_id for r in runs if frozen.get(r.spec.run_id) != r.config_hash]
    if bad:
        print(f"config hash differs from the pre-registration for {bad}")
        return 1
    todo = [r for r in runs if run_status(Path(args.results), r.spec.run_id) not in ("complete", "numerical_failure")]
    rem = remaining_budget(plan, ledger(args.results), "ablation")
    need = sum(r.nominal_steps for r in todo)
    print(f"ablation: {len(todo)}/{len(runs)} runs to execute, {need:,} train transitions; remaining {rem}")
    for r in runs:
        print(f"  {r.spec.run_id:70s} {run_status(Path(args.results), r.spec.run_id) or 'new'}")
    if args.dry_run or not todo:
        return 0
    execute(todo, args.gpus.split(","), args.config, Path(args.results), args.configs_dir, "cpu", plan, "ablation",
            extra_manifest={"preregistration_ablation_sha256": sha256_file(pr_path)},
            log=lambda s: print(time.strftime("%H:%M:%S"), s, flush=True))
    write_json(Path(args.results) / "resources" / "ledger.json", ledger(args.results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
