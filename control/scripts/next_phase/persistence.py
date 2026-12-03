#!/usr/bin/env python
"""Stage 2 persistence of the SC correction across rounds (configs/next_phase/DESIGN.md section 6, bullet 2).

Offline, on the diag checkpoints of SC-off runs (no env steps).  See sc_rl.next_phase.stage2.persistence for the
statistics.  Example (the pilot runs, 2 worker processes):

    .venv/bin/python scripts/next_phase/persistence.py --out <scratch>/stage2_persistence/persistence.json --workers 2

--glob     run-directory glob (relative paths are resolved against the repository root);
           default results/next_phase/runs/fu.pilot_stress.*
--groups   dense groups "name:diag_a,diag_b,...;name2:..." (pairs within each group and across groups);
           default "g05:diag_050,diag_051,diag_052,diag_053;g09:diag_090,diag_091,diag_092,diag_093"
--sequence coarse sequence for rho versus gap, comma separated; default diag_010,...,diag_090
--K        auxiliary draws for Gaussian centres (default 1024)
--workers  single-thread spawn processes (default 2)
--cache    per-checkpoint npz cache (default <out without .json>_cache); rerunning with the same settings reuses it
--arms     off (default) | on | all: which SC arm's runs to include
--all-status  include runs whose status.json is not "complete"
--boot     per-checkpoint episode-bootstrap resamples of the within-batch self-check and the bias-corrected
           sensitivity variant (default 2000; 0 = off)
--n-boot   seed-bootstrap draws when there are too many seeds to enumerate (default 10000)
--table    markdown summary tables (default <out without .json>_table.md)

Denominators: the main numbers use the within-batch U-statistics with the batch advantage normalisation linearised
(sc_rl.next_phase.stage2.persistence docstring); "sensitivity" in the JSON and the second table give the
bootstrap-bias-corrected and the naive (drift.py) variants.

Outputs go only to --out, --cache and --table; paths under configs/ or under results/ outside results/next_phase/stage2 are refused.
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

import torch  # noqa: E402

from sc_rl.next_phase.stage2 import persistence as PS  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_GLOB = "results/next_phase/runs/fu.pilot_stress.*"


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def parse_groups(spec: str) -> dict:
    out = {}
    for i, part in enumerate(x for x in spec.split(";") if x.strip()):
        name, _, members = part.partition(":") if ":" in part else (f"g{i}", "", part)
        m = tuple(n.strip() for n in members.split(",") if n.strip())
        if len(m) < 2:
            raise SystemExit(f"group {name!r} needs >= 2 checkpoints")
        out[name.strip()] = m
    return out


def inside(p: Path, root: Path) -> bool:
    try:
        p.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def select_runs(pattern: str, arms: str, all_status: bool) -> tuple[list[dict], dict]:
    pat = pattern if os.path.isabs(pattern) else str(REPO / pattern)
    targets, excluded = [], {}
    for d in sorted(Path(x) for x in glob.glob(pat)):
        mf = d / "manifest.json"
        if not d.is_dir() or not mf.exists():
            excluded["no_manifest"] = excluded.get("no_manifest", 0) + 1
            continue
        cfg = json.loads(mf.read_text())["config"]
        sc = bool(cfg.get("sc", False))
        if (arms == "off" and sc) or (arms == "on" and not sc):
            excluded["arm"] = excluded.get("arm", 0) + 1
            continue
        st = d / "status.json"
        state = json.loads(st.read_text()).get("state") if st.exists() else None
        if not all_status and state != "complete":
            excluded[f"status_{state}"] = excluded.get(f"status_{state}", 0) + 1
            continue
        targets.append({"run_dir": str(d), "run_id": d.name, "cell": PS.cell_of(d.name), "seed": int(cfg["seed"]),
                        "lag": int(cfg["lag"]), "algo": cfg["algo"], "sc": sc, "status": state})
    return targets, excluded


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glob", default=DEFAULT_GLOB)
    ap.add_argument("--groups", default=";".join(f"{g}:{','.join(m)}" for g, m in PS.DEFAULT_GROUPS.items()))
    ap.add_argument("--sequence", default=",".join(PS.DEFAULT_SEQUENCE))
    ap.add_argument("--K", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--arms", choices=("off", "on", "all"), default="off")
    ap.add_argument("--all-status", action="store_true")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--table", default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(1)
    out = Path(a.out)
    cache = Path(a.cache) if a.cache else out.with_name(out.stem + "_cache")
    table = Path(a.table) if a.table else out.with_name(out.stem + "_table.md")
    for p in (out, cache, table):
        allowed = inside(p, REPO / "results" / "next_phase" / "stage2")      # the Stage 2 output area
        if (inside(p, REPO / "results") and not allowed) or inside(p, REPO / "configs"):
            log(f"[refuse] {p} is under results/ (outside results/next_phase/stage2) or configs/")
            return 2
    if a.workers > 2:
        log(f"[warn] {a.workers} workers: Stage 1 uses 32 of the 40 cores; this diagnostic was planned with <= 2")
    groups, sequence = parse_groups(a.groups), tuple(n.strip() for n in a.sequence.split(",") if n.strip())
    targets, excluded = select_runs(a.glob, a.arms, a.all_status)
    if not targets:
        log(f"[refuse] no runs match {a.glob} (excluded: {excluded})")
        return 2
    t0, c0 = time.time(), sum(os.times()[:4])
    log(f"persistence: {len(targets)} runs (excluded {excluded}), groups {list(groups)}, sequence of "
        f"{len(sequence)}, K={a.K}, {a.workers} workers, cache {cache}")
    res = PS.persistence(targets, groups, sequence, a.K, a.workers, cache, a.n_boot, log, boot=a.boot)
    res["settings"].update({"glob": a.glob, "arms": a.arms, "all_status": a.all_status, "cache": str(cache),
                            "runs": [{k: t[k] for k in ("run_id", "cell", "seed", "lag", "algo", "sc", "status")}
                                     for t in targets], "excluded_runs": excluded,
                            "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "wall_seconds": time.time() - t0, "cpu_seconds_parent": sum(os.times()[:4]) - c0})
    try:
        from sc_rl.next_phase.freeze import analysis_code_hashes

        res["settings"]["analysis_code"] = analysis_code_hashes()
    except Exception as e:  # noqa: BLE001
        res["settings"]["analysis_code"] = f"unavailable: {e!r}"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(PS.json_clean(res), indent=1))
    os.replace(tmp, out)
    gnames = tuple(groups)
    md = [f"# Stage 2 persistence ({len(targets)} runs, {a.glob})", "",
          "Exploratory; seed bootstrap over the available seeds (3 pilot seeds: coarse indication only).", ""]
    if len(gnames) >= 2:
        md.append(PS.summary_table(res, gnames[:2], title="Main (linearised denominators)"))
        if res.get("sensitivity"):
            md += ["### Denominator sensitivity", "", PS.sensitivity_table(res, gnames[:2])]
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text("\n".join(md))
    for cell, c in res["cells"].items():
        p, g = c["pairs"], c["groups"]

        def rho(fam, bn, pt):
            v = p.get(fam, {}).get(bn, {}).get(pt, {}).get("rho_pooled", float("nan"))
            return float("nan") if v is None else v

        def af(grp, tag):
            v = g.get(grp, {}).get(f"af_{tag}", {}).get("af_pooled", float("nan"))
            return float("nan") if v is None else v

        within = " ".join(f"{fam[7:]} {rho(fam, 'all', 'corr'):+.2f}" for fam in p if fam.startswith("within:"))
        log(f"  {cell}: corr within {within} | AF corr " + " ".join(f"{k} {af(k, 'corr'):.2f}" for k in g)
            + " | AF base " + " ".join(f"{k} {af(k, 'base'):.2f}" for k in g))
    log(f"skipped checkpoints: {res['skipped']}; wrote {out} and {table}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
