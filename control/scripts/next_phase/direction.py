"""Stage 2 direction diagnostic D (configs/next_phase/DESIGN.md section 6): CLI.

run        For each (run, checkpoint), collect fresh behaviour and on-policy batches and write
           <out-dir>/<run_id>/<name>.json and .npz (sc_rl.next_phase.stage2.direction.direction_checkpoint).
           Resumable: an existing JSON with the same settings is skipped (other settings or an older format:
           refused).  Single-thread spawn workers.  TIS+GAE runs only; others are reported as refused.
           z = est / se uses a delete-one-group jackknife over --groups groups: refer it to t with
           df = groups - 1 (each statistic carries "df" and the t p-value "p"); prefer --groups 32.
summarize  Pool every JSON under --in-dir per (cell, arm) across seeds and checkpoints and write a summary JSON
           (mean with a t interval over seed means; `stacked` pooled-ratio values without selection on
           noise-dominated checkpoints; the seed bootstrap is descriptive only).

Examples:
  .venv/bin/python scripts/next_phase/direction.py run \\
      --glob 'results/next_phase/runs/fu.pilot_stress.lunar.tis_gae.L16.c1.*.s0' --names diag_050 \\
      --beh-batches 64 --onp-batches 64 --groups 32 --workers 2 --out-dir /path/to/scratch/direction
  .venv/bin/python scripts/next_phase/direction.py summarize --in-dir /path/to/scratch/direction \\
      --out /path/to/scratch/direction/summary.json
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS = ROOT / "results" / "next_phase" / "runs"


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def resolve_runs(args) -> list[Path]:
    runs: list[Path] = []
    if args.glob:
        runs += [Path(p) for p in sorted(glob.glob(args.glob)) if Path(p).is_dir()]
    if args.run_ids:
        for line in Path(args.run_ids).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = Path(line)
            runs.append(p if p.is_dir() else Path(args.runs_root) / line)
    seen, out = set(), []
    for r in runs:
        if str(r) not in seen:
            seen.add(str(r))
            out.append(r)
    return out


def cmd_run(args) -> int:
    from sc_rl.next_phase.drift import run_pool
    from sc_rl.next_phase.stage2 import direction as DI

    runs = resolve_runs(args)
    if not runs:
        log("no run directories matched")
        return 2
    names = [n.strip() for n in args.names.split(",") if n.strip()]
    jobs = []
    for r in runs:
        if not (r / "manifest.json").exists():
            log(f"skip {r.name}: no manifest.json")
            continue
        for n in names:
            jobs.append((str(r), n, str(args.out_dir), args.beh_batches, args.onp_batches, args.groups, args.K,
                         args.seed, args.include_is, args.gj_baseline, args.fit_batches))
    DI._check_counts(args.beh_batches, args.onp_batches, args.groups)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    log(f"{len(jobs)} checkpoint jobs, {args.workers} workers -> {args.out_dir}")
    t0 = time.time()
    rows = run_pool(DI.run_job, jobs, args.workers, log, "direction checkpoints")
    for row in rows:
        log(json.dumps(row))
    n_skip = sum(1 for r in rows if "skip" in r and r["skip"] != "exists")
    log(f"done in {time.time() - t0:.1f} s; {len(rows) - n_skip} ok/existing, {n_skip} refused/missing/error")
    return 0


def cmd_summarize(args) -> int:
    from sc_rl.next_phase.stage2 import direction as DI
    from sc_rl.utils import read_json, write_json

    paths = sorted(Path(args.in_dir).glob("*/*.json"))
    res = [read_json(p) for p in paths]
    res = [r for r in res if r.get("format") == DI.FORMAT]
    if not res:
        log(f"no direction results under {args.in_dir}")
        return 2
    summ = DI.summarize(res, n_boot=args.n_boot, boot_seed=args.boot_seed)
    summ["inputs"] = [str(p) for p in paths]
    write_json(args.out, summ)
    keys = ("cos.c.gJ", "cos.c.gS", "dcos.a.gJ", "gainn.diff.gJ", "cos.gS.gJ")
    for cell, e in summ["cells"].items():
        parts = []
        for k in keys:
            s = e["stats"].get(k, {})
            if s.get("n"):
                parts.append(f"{k}={s['mean']:+.3g} ({s['n_pos']}+/{s['n_neg']}-)")
            st = s.get("stacked") or {}
            if st.get("defined"):
                parts.append(f"stacked={st['est']:+.3g}")
            if s.get("n_nonfinite"):
                parts.append(f"[{s['n_nonfinite']} non-finite dropped]")
        log(f"{cell} n={e['n_checkpoints']} seeds={e['seeds']}: " + "  ".join(parts))
    log(f"wrote {args.out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the diagnostic on checkpoints")
    r.add_argument("--glob", help="glob of run directories")
    r.add_argument("--run-ids", help="file with one run id (under --runs-root) or run directory per line")
    r.add_argument("--runs-root", default=str(DEFAULT_RUNS))
    r.add_argument("--names", default="diag_050,diag_090", help="comma-separated diag checkpoint names")
    r.add_argument("--beh-batches", type=int, default=64)
    r.add_argument("--onp-batches", type=int, default=64)
    r.add_argument("--groups", type=int, default=32,
                   help="jackknife groups (both sides; batch counts must be multiples); z ~ t with df = groups - 1")
    r.add_argument("--K", type=int, default=None, help="Gaussian aux draws per state (default: the run's aux_k)")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--include-is", action="store_true", help="also the untruncated-IS direction and step")
    r.add_argument("--gj-baseline", choices=("critic", "fit"), default="critic",
                   help="gJ baseline: the saved critic (default) or a fit on --fit-batches independent batches")
    r.add_argument("--fit-batches", type=int, default=8)
    r.add_argument("--out-dir", required=True)
    s = sub.add_parser("summarize", help="pool results per (cell, arm)")
    s.add_argument("--in-dir", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n-boot", type=int, default=10000)
    s.add_argument("--boot-seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        if not args.glob and not args.run_ids:
            ap.error("run needs --glob or --run-ids")
        return cmd_run(args)
    return cmd_summarize(args)


if __name__ == "__main__":
    sys.exit(main())
