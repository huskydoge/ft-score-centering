#!/usr/bin/env python
"""NP report builder: figures + mechanical tables (no prose conclusions) from the Stage 1 analysis outputs.

  report.py --analysis PATH --out DIR [--configs-root DIR] [--results-root DIR] [--drift PATH] [--direction PATH]
            [--persistence PATH] [--no-curves] [--allow-interim-curves] [--pilot-curves]
  report.py --pilot-curves-only --out DIR [--results-root DIR]

--analysis      `run_next.py analyze` output (required), e.g. results/next_phase/analysis/stage1.json
--configs-root  gates.json, preregistration.json, run_manifest.json are read from here (default configs/next_phase)
--results-root  run directories for learning curves, resources and run states (default results/next_phase)
--drift         `run_next.py drift` output (e.g. results/next_phase/diagnostics/drift_cells.json); optional
--direction     `direction.py summarize` output; optional, read defensively
--persistence   persistence summary; optional, read defensively
--out           output directory (required): figures/*.png, report_tables.md, report_data.json
--no-curves     skip the Stage 1 learning curves (no run directory is read for them)
--allow-interim-curves  draw the Stage 1 learning curves (SC-off vs SC-on outcomes) even when the analysis is
                interim; without it an interim analysis gets no Stage 1 curves (a note says why)
--pilot-curves  also plot the Stage 0 pilot learning curves (SC-off, grouped by pilot config)
--pilot-curves-only  only the pilot learning curves (+ pilot_curves.json); --analysis is then not needed

Everything is read-only except --out, which may not lie inside the configs root or inside <results>/runs.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sc_rl.next_phase.plan import CONFIGS, RESULTS  # noqa: E402
from sc_rl.next_phase.stage2.report import build_pilot_curves, build_report  # noqa: E402


def _inside(p: Path, root: Path) -> bool:
    p, root = p.resolve(), root.resolve()
    return p == root or root in p.parents


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", default=None)
    ap.add_argument("--configs-root", default=str(CONFIGS))
    ap.add_argument("--results-root", default=str(RESULTS))
    ap.add_argument("--drift", default=None)
    ap.add_argument("--direction", default=None)
    ap.add_argument("--persistence", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-curves", action="store_true")
    ap.add_argument("--allow-interim-curves", action="store_true")
    ap.add_argument("--pilot-curves", action="store_true")
    ap.add_argument("--pilot-curves-only", action="store_true")
    args = ap.parse_args(argv)
    if not args.analysis and not args.pilot_curves_only:
        ap.error("--analysis is required (unless --pilot-curves-only)")
    out = Path(args.out)
    configs, results = Path(args.configs_root), Path(args.results_root)
    for root, why in ((configs, "the configs root (frozen inputs)"), (CONFIGS, "configs/next_phase (frozen inputs)"),
                      (results / "runs", "the run directories"), (RESULTS / "runs", "results/next_phase/runs")):
        if _inside(out, root):
            print(f"[refuse] --out {out} lies inside {why}; pick a separate directory", file=sys.stderr)
            return 2
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:  # noqa: BLE001 - torch is not needed for the report itself
        pass
    if args.pilot_curves_only:
        build_pilot_curves(results, out)
        return 0
    build_report(args.analysis, out, configs_root=configs, results_root=results, drift=args.drift,
                 direction=args.direction, persistence=args.persistence, curves=not args.no_curves,
                 pilot_curves=args.pilot_curves, allow_interim_curves=args.allow_interim_curves)
    return 0


if __name__ == "__main__":
    sys.exit(main())
