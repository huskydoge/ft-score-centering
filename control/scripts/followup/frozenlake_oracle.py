#!/usr/bin/env python
"""FrozenLake-v1 finite-horizon exact-DP mechanism oracle (FOLLOWUP_PROPOSAL.md 3.1, 4, 7.1).

Runs sc_rl.followup.frozenlake.oracle_suite: exact probe sweep (PG/SC/TIS/TIS SC/IS/IS SC x baselines
zero / init_exact / state_exact / group_loo), support-gap and V-trace probes, and Monte Carlo validation on
the real gymnasium environment.  CPU only, single thread.  Mechanism evidence, not RL training.

    python scripts/followup/frozenlake_oracle.py [--out results/followup/oracle/frozenlake] [--config cfg.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "followup" / "oracle" / "frozenlake"))
    ap.add_argument("--config", default=None, help="optional JSON file with overrides of SUITE_DEFAULTS")
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    from sc_rl.followup.frozenlake import oracle_suite

    cfg = json.loads(Path(args.config).read_text()) if args.config else None
    s = oracle_suite(Path(args.out), cfg)
    brief = {k: s[k] for k in ("J_star", "J0_uniform", "gate_threshold", "all_hard_checks_passed", "checks",
                               "mc_transitions", "mc_budget", "wall_seconds")}
    brief["failed_mc_checks"] = [k for k, v in s["mc_checks"].items() if not v]
    brief["predictions"] = {k: v["outcome"] for k, v in s["predictions"].items()}
    print(json.dumps(brief, indent=2))
    print(f"wrote {args.out}")
    return 0 if s["all_hard_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
