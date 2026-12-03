"""Child entry point of every NP Stage 1 run: the follow-up runner behind a per-process training-code check.

DESIGN.md section 1: every run of this phase uses the one training-code hash recorded at freeze.  The follow-up
runner (sc_rl.followup.runner) re-checks only the run's config hash against the frozen manifest, and the driver's
verify() runs once per `confirm` invocation, so an edit to any FOLLOWUP_CODE file during a multi-day confirm would
otherwise train every later launch on the new code and still record it as complete.  This wrapper refuses, in
the child itself, when extra["frozen_code_hash"] is set and differs from the code the child is about to run.

Order matters: the trainer modules are imported first and hashed afterwards.  An edit before the import changes
the hash (refusal); an edit after the hash does not reach the already-imported code; an edit in between gives a
false refusal at worst, never a silent mismatch.  The trainer records its own followup_code_hash() in the run
manifest, which `status` / `analyze` audit against the preregistration afterwards (sc_rl.next_phase.analyze.
run_audit).  A refused run gets the follow-up runner's refusal state (status "error", "refused to start: ...",
exit 4); after the code is restored, `confirm --retry-errors` resumes it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..utils import write_json

REFUSED = 4                                   # same exit code as the follow-up runner's frozen-manifest refusal


def code_problem(extra: dict | None) -> str | None:
    """None if the run may start; otherwise why not.  Imports the training code before hashing it."""
    want = (extra or {}).get("frozen_code_hash")
    if not want:
        return None
    from ..followup import trainer  # noqa: F401  -- load every module the run executes, then hash the files
    from ..followup.config import followup_code_hash

    now = followup_code_hash()
    return None if now == want else f"training code {now} differs from the frozen code hash {want}"


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--extra-manifest", default=None)
    args, _ = ap.parse_known_args(argv)
    extra = json.loads(args.extra_manifest) if args.extra_manifest else None
    problem = code_problem(extra)
    if problem:
        rid = json.loads(args.spec)["run_id"]
        d = Path(args.results) / "runs" / rid
        d.mkdir(parents=True, exist_ok=True)
        write_json(d / "status.json", {"state": "error", "message": f"refused to start: {problem}"})
        print(json.dumps({"run_id": rid, "state": "refused", "reason": problem}), flush=True)
        return REFUSED
    from ..followup.runner import main as followup_main

    return followup_main(argv)


if __name__ == "__main__":
    sys.exit(main())
