#!/usr/bin/env python
"""Next-phase ("NP") study driver (configs/next_phase/DESIGN.md, experiment_matrix.yaml `next_phase:`).

  pilot [--fallback-task T] [--dry-run] [--retry-errors]
        Stage 0 SC-off pilots (block pilot_stress, tuning eval seeds, full nominal length).  With --fallback-task T:
        the c = 1.5 pilots (N, D1, D2, Z) of task T, allowed only after gates.json says T's (c = 1, N) failed G1.
        Refused once frozen (Stage 0 is closed).
  gates [--out DIR]          G1 / G2 / G3 from the SC-off pilots -> <configs>/gates.json and <results>/pilot/
        gate_checkpoints.json (never reads SC-on runs).  Once frozen, both are frozen inputs: gates then refuses
        unless --out DIR is given, which writes the recomputation to DIR only (for inspection).
  freeze [--force-refreeze]  preregistration.json + run_manifest.json (+ .sha256, + byte copies of the frozen
        inputs in <configs>/frozen_inputs/); refuses once any run started
  confirm [--layers np_A,np_B] [--dry-run] [--retry-errors] [--verbose]
        verify every frozen hash (prereg, manifest content, matrix, DESIGN.md, gates.json, resolutions, training
        code), then run the frozen Stage 1 runs through the follow-up executor (pairs admitted atomically).  verify
        is repeated before every launch, and each child refuses if the training code differs from the frozen hash
        (sc_rl.next_phase.runner).  SIGTERM / SIGHUP stop the driver cleanly (children terminated and waited for).
  status                     run counts by layer / cell / label / state (pilots and frozen runs), run audit
  drift [--glob PAT] [--names diag_050,diag_090] [--seeds-per-cell 10] [--out PATH]
        Stage 2 offline drift split (no env steps) -> <results>/diagnostics/drift_cells.json
  analyze [--allow-deviation] [--out PATH]
        the pre-registered Stage 1 analysis (sc_rl.next_phase.analyze) -> <results>/analysis/stage1.json.  Refuses
        if a frozen file, the analysis code, a run's recorded code / config hash or the drift file's provenance
        differs from the freeze, unless --allow-deviation (then every deviation is listed in the output).
Common flags (after the subcommand): --max-jobs 32 (training processes; the executor caps at
resources.max_concurrent_jobs), --workers 16 (offline analysis processes), --configs-root, --results-root (scratch
copies for smoke tests).  Run ids are stable, so re-invoking a stage resumes instead of re-billing.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import signal
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sc_rl.followup.schedule import budget_state, execute, record_extra, status, to_execute  # noqa: E402
from sc_rl.next_phase import analyze as AN  # noqa: E402
from sc_rl.next_phase import drift as DR  # noqa: E402
from sc_rl.next_phase.freeze import analysis_code_changes, analysis_code_hashes, freeze, frozen_runs, verify  # noqa: E402
from sc_rl.next_phase.gates import compute_gates  # noqa: E402
from sc_rl.next_phase.plan import (CONFIGS, NP_BLOCKS, RESULTS, Roots, ensure_resolutions, load_np_matrix,  # noqa: E402
                                   pilot_plan, plan_summary)
from sc_rl.utils import read_json, sha256_file, write_json  # noqa: E402

LOG_FILE: Path | None = None


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if LOG_FILE is not None:
        with open(LOG_FILE, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d')} {line}\n")


NP_RUNNER = "sc_rl.next_phase.runner"


@contextlib.contextmanager
def signals_exit():
    """SIGTERM / SIGHUP raise SystemExit while the executor runs, so its cleanup terminates and waits for every
    child (the default action of these signals kills the driver without running `finally`, leaving its runners
    orphaned).  A signal that is ignored on entry (SIGHUP under nohup) stays ignored; after the first signal both
    are ignored so the cleanup itself cannot be interrupted (SIGKILL still works)."""
    sigs = [s for s in (signal.SIGTERM, signal.SIGHUP) if signal.getsignal(s) is not signal.SIG_IGN]
    old = {s: signal.getsignal(s) for s in sigs}

    def handler(signum, frame):
        for s in sigs:
            signal.signal(s, signal.SIG_IGN)
        log(f"[signal] {signal.Signals(signum).name}: stopping, terminating children")
        raise SystemExit(128 + signum)

    for s in sigs:
        signal.signal(s, handler)
    try:
        yield
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def is_frozen(roots: Roots) -> bool:
    return roots.prereg.exists() or roots.manifest.exists()


def run_block(runs, M, roots: Roots, args, extra: dict | None, verbose: bool = True, runner: str | None = None,
              preflight=None) -> dict:
    todo, skipped = to_execute(runs, roots.results, retry_errors=getattr(args, "retry_errors", False))
    for why, n in sorted(Counter(w for _, w in skipped).items()):
        log(f"[skip] {n} runs: {why}")
    if getattr(args, "dry_run", False):
        st = budget_state(M, roots.results)
        s = plan_summary(todo)
        log(f"[dry-run] {len(todo)} runs to launch, {s['nominal_total'] / 1e6:.1f}M nominal train steps, "
            f"{sum(r.expected_eval for r in todo) / 1e6:.1f}M expected eval; budget used so far train "
            f"{st['train_total'] / 1e6:.2f}M eval {st['eval_total'] / 1e6:.2f}M")
        for b, n in s["by_block"].items():
            log(f"   block {b}: {n}")
        for c, n in s["by_cell"].items():
            log(f"   {c}: {n}")
        if verbose:
            for r in todo:
                log(f"   {r.spec.run_id}  N={r.nominal}  max_batch={r.max_batch}  block={r.budget_block}")
        return {"dry_run": True, "todo": [r.spec.run_id for r in todo]}
    if not todo:
        log("nothing to launch")
        return {"launched": []}
    with signals_exit():
        out = execute(todo, M, roots.results, roots.configs, extra, max_jobs=args.max_jobs, log=log, runner=runner,
                      preflight=preflight)
    log(f"executor: launched {len(out['launched'])}, finished {Counter(out['finished'].values())}, "
        f"budget-censored {len(out['budget_censored'])}" + (f", orphans watched {len(out['orphans_watched'])}"
                                                            if out["orphans_watched"] else "")
        + (f"; STOPPED: {out['stopped']}" if out["stopped"] else ""))
    return out


def cmd_pilot(args, M, roots: Roots) -> int:
    if is_frozen(roots):
        log("[refuse] the study is frozen: Stage 0 is closed (pilots after the freeze feed no decision)")
        return 2
    res = ensure_resolutions(roots, log)
    if args.fallback_task:
        t = args.fallback_task
        g = read_json(roots.gates) if roots.gates.exists() else None
        info = (g or {}).get("G1", {}).get("tasks", {}).get(t)
        if not info or not info.get("fallback_required"):
            log(f"[refuse] gates.json does not require a c = 1.5 fallback for {t!r} (run gates after the pilots)")
            return 2
        runs = [r for r in pilot_plan(M, res, (t,)) if r.extra["fallback"]]
    else:
        runs = pilot_plan(M, res)
    if any(M["methods"][r.spec.method].get("sc") for r in runs):
        raise RuntimeError("pilots are SC-off only")
    log(f"pilot: {len(runs)} SC-off runs" + (f" (c = 1.5 fallback of {args.fallback_task})" if args.fallback_task else ""))
    run_block(runs, M, roots, args, extra={"np_stage": "pilot"})
    return 0


def cmd_gates(args, M, roots: Roots) -> int:
    rows_frozen = roots.results / "pilot" / "gate_checkpoints.json"
    if args.out:
        out_dir = Path(args.out).resolve()
        gates_path, rows_file = out_dir / "gates.json", out_dir / "gate_checkpoints.json"
        if gates_path in (roots.gates, roots.prereg, roots.manifest) or rows_file == rows_frozen.resolve() \
                or out_dir == (roots.configs / "frozen_inputs").resolve():
            log(f"[refuse] --out {out_dir} would overwrite the gate files themselves; pick a separate directory")
            return 2
    elif is_frozen(roots):
        log("[refuse] the study is frozen: gates.json and the gate checkpoint rows are frozen inputs of Stage 1 "
            "(rewriting them would block confirm). Use `gates --out DIR` to recompute into DIR for inspection")
        return 2
    else:
        gates_path, rows_file = roots.gates, rows_frozen
    if not roots.resolutions.exists() and is_frozen(roots):
        log("[refuse] pilot_resolutions.json missing in a frozen study")
        return 2
    res = ensure_resolutions(roots, log)
    g = compute_gates(M, roots, res, args.workers, log, rows_file=rows_file)
    write_json(gates_path, g)
    log(f"wrote {gates_path}: complete={g['complete']}" + (f"; pending: {g['pending'][:5]}"
                                                          + (" ..." if len(g["pending"]) > 5 else "") if g["pending"] else ""))
    if args.out:
        if not roots.gates.exists():
            log(f"recomputation only: there is no {roots.gates} to compare with")
        else:
            same = read_json(roots.gates).get("resolved") == read_json(gates_path).get("resolved")
            log(f"recomputation only: {roots.gates} is untouched; the recomputed `resolved` decisions are "
                + ("identical" if same else "DIFFERENT"))
        return 0
    for t, v in g["G1"]["tasks"].items():
        if v["fallback_required"] and v["c1_status"] == "fallback_required":
            log(f"G1: {t} (c=1, N) failed -> run `pilot --fallback-task {t}`, then gates again")
    return 0


def cmd_freeze(args, M, roots: Roots) -> int:
    return freeze(M, roots, ensure_resolutions(roots, log), args.force_refreeze, log)


def cmd_confirm(args, M, roots: Roots) -> int:
    errs = verify(roots)
    if errs:
        for e in errs:
            log(f"[refuse] {e}")
        return 2
    runs = frozen_runs(roots)
    if args.layers:
        keep = set(args.layers.split(","))
        if keep - set(NP_BLOCKS):
            log(f"[refuse] unknown layers {sorted(keep - set(NP_BLOCKS))}; known {NP_BLOCKS}")
            return 2
        runs = [r for r in runs if r.spec.block in keep]
    log(f"confirm: {len(runs)} frozen runs" + (f" in {args.layers}" if args.layers else ""))
    pre = read_json(roots.prereg)
    ch = analysis_code_changes(pre)
    if ch:
        log(f"[warn] analysis code changed since freeze ({ch}): training is unaffected, but `analyze` will report "
            "a deviation from the preregistered analysis")
    # frozen_code_hash: checked by the child (sc_rl.next_phase.runner) after it imports the training code.  Not
    # "code_hash": the trainer merges `extra` into its manifest, which would overwrite the hash it records.
    extra = {"frozen_manifest": roots.manifest.name, "preregistration_sha256": sha256_file(roots.prereg),
             "frozen_code_hash": pre["code_hash"], "np_stage": "confirm"}

    def preflight() -> str | None:
        errs = verify(roots)
        return "; ".join(errs) if errs else None

    out = run_block(runs, M, roots, args, extra, verbose=args.verbose, runner=NP_RUNNER, preflight=preflight)
    if out.get("dry_run"):
        return 0
    launched = set(out.get("launched", []))
    rows = [r for r in read_json(roots.manifest)["runs"] if r["run_id"] in launched]
    au = AN.run_audit(roots.results, pre, rows)
    for k in ("code_hash_mismatch", "config_hash_mismatch"):
        if au[k]:
            log(f"[AUDIT] {len(au[k])} launched runs have a {k.replace('_', ' ')}, e.g. {au[k][:2]}: they are not "
                "the preregistered treatment and `analyze` excludes them")
    return 2 if out.get("stopped") else 0


def cmd_status(args, M, roots: Roots) -> int:
    res = read_json(roots.resolutions) if roots.resolutions.exists() else {}
    every = pilot_plan(M, res, tuple(M["next_phase"]["lags"]))
    fb = sorted({r.extra["task"] for r in every if r.extra["fallback"] and status(roots.results, r.spec.run_id)})
    pilots = pilot_plan(M, res, fb)
    by = {}
    for r in pilots:
        by.setdefault(r.extra["key"], Counter())[status(roots.results, r.spec.run_id) or "not_started"] += 1
    tot = Counter(s for c in by.values() for s in c.elements())
    log(f"pilots: {len(pilots)} planned ({dict(tot)})" + (f"; fallback tasks {fb}" if fb else ""))
    for k, c in by.items():
        log(f"   {k}: {dict(c)}")
    if roots.gates.exists():
        g = read_json(roots.gates)
        log(f"gates.json: complete={g['complete']}, W " + ", ".join(f"{t}={v['W']} ({v['W_status']})" for t, v in
                                                                    g["resolved"]["tasks"].items()))
    if not roots.manifest.exists():
        log("not frozen")
        return 0
    rows = read_json(roots.manifest)["runs"]
    cells: dict = {}
    for r in rows:
        k = (r["spec"]["block"], r["np"]["cell"], r["np"]["label"])
        cells.setdefault(k, Counter())[status(roots.results, r["run_id"]) or "not_started"] += 1
    tot = Counter(s for c in cells.values() for s in c.elements())
    log(f"frozen Stage 1: {len(rows)} runs ({dict(tot)}); verify: {verify(roots) or 'ok'}")
    pre = read_json(roots.prereg) if roots.prereg.exists() else None
    if pre:
        au = AN.run_audit(roots.results, pre, rows)
        log(f"run audit: {au['checked']} manifests, code-hash mismatches {len(au['code_hash_mismatch'])}, config-hash "
            f"mismatches {len(au['config_hash_mismatch'])}" + (f", e.g. {(au['code_hash_mismatch'] + au['config_hash_mismatch'])[:2]}"
                                                              if au["code_hash_mismatch"] or au["config_hash_mismatch"] else ""))
        log(f"analysis code vs freeze: {analysis_code_changes(pre) or 'unchanged'}")
    for blk in NP_BLOCKS:
        bc = Counter(s for (b, _, _), c in cells.items() if b == blk for s in c.elements())
        if bc:
            log(f" {blk}: {dict(bc)}")
            for (b, cell, lab), c in cells.items():
                if b == blk:
                    log(f"   {cell} [{lab}]: {dict(c)}")
    return 0


def cmd_drift(args, M, roots: Roots) -> int:
    t0, c0 = time.time(), sum(os.times()[:4])
    np_ = M["next_phase"]
    names = args.names.split(",") if args.names else list(np_["dose_response"]["checkpoints"])
    n_seeds = int(args.seeds_per_cell or np_["dose_response"]["seeds_per_cell"])
    targets, mode = [], "glob" if args.glob else "manifest"
    if args.glob:
        for d in sorted((roots.results / "runs").glob(args.glob)):
            if not (d / "manifest.json").exists():
                continue
            cfg = read_json(d / "manifest.json")["config"]
            targets.append({"run_dir": d, "run_id": d.name, "cell": DR.cell_of_run_id(d.name),
                            "arm": "on" if cfg.get("sc") else "off", "seed": int(cfg["seed"]), "lag": int(cfg["lag"]),
                            "names": names, "label": None})
        keep = {}
        for t in sorted(targets, key=lambda t: t["seed"]):
            keep.setdefault(t["cell"], set())
            if len(keep[t["cell"]]) < n_seeds:
                keep[t["cell"]].add(t["seed"])
        targets = [t for t in targets if t["seed"] in keep[t["cell"]]]
    else:
        if not roots.manifest.exists():
            log("[refuse] not frozen: pass --glob to select runs")
            return 2
        pre = read_json(roots.prereg)
        first = {c["cell"]: set(c["seeds"][:n_seeds]) for c in pre["cells"]}
        for r in read_json(roots.manifest)["runs"]:
            s = int(r["spec"]["seed"])
            if s in first[r["np"]["cell"]]:
                targets.append({"run_dir": roots.results / "runs" / r["run_id"], "run_id": r["run_id"],
                                "cell": r["np"]["cell"], "arm": r["np"]["arm"], "seed": s, "lag": int(r["spec"]["lag"]),
                                "names": names, "label": r["np"]["label"]})
    g2 = np_["gates"]["G2"]
    log(f"drift: {len(targets)} runs x {len(names)} checkpoints on {args.workers} workers")
    out = DR.drift_cells(targets, args.workers, int(g2["gaussian_center_k"]), int(g2["aux_seed"]), log)
    out.update({"computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "names": names,
                "seeds_per_cell": n_seeds, "env_steps": 0, "mode": mode, "glob": args.glob,
                "analysis_code": analysis_code_hashes()})
    path = Path(args.out) if args.out else roots.results / "diagnostics" / "drift_cells.json"
    write_json(path, out)
    record_extra(roots.results, {"phase": "np_offline", "kind": "drift split (frozen-buffer)", "train_transitions": 0,
                                 "eval_transitions": 0, "wall_seconds": time.time() - t0,
                                 "cpu_seconds": sum(os.times()[:4]) - c0})
    for cell, v in out["cells"].items():
        log(f"   {cell}: " + "; ".join(f"{a}: S={v[a]['S']:.3g} n={v[a]['n_checkpoints']} var_ratio="
                                      f"{v[a]['noise_var_ratio_sc_over_base']:.3g}" for a in ("off", "on") if a in v))
    log(f"wrote {path}")
    return 0


def cmd_analyze(args, M, roots: Roots) -> int:
    errs = verify(roots) if roots.prereg.exists() else ["not frozen: nothing to analyse"]
    if not roots.prereg.exists() or any("sidecar" in e for e in errs):
        for e in errs:
            log(f"[refuse] {e}")
        return 2
    pre = read_json(roots.prereg)
    problems = [f"frozen files: {e}" for e in errs]
    problems += [f"analysis code changed since freeze: {f}" for f in analysis_code_changes(pre)]
    au = AN.run_audit(roots.results, pre, read_json(roots.manifest)["runs"])
    problems += [f"run {x['run_id']}: training code {x['code_hash']} != frozen {pre['code_hash']}"
                 for x in au["code_hash_mismatch"]]
    problems += [f"run {x['run_id']}: config hash differs from the frozen manifest" for x in au["config_hash_mismatch"]]
    dpath = roots.results / "diagnostics" / "drift_cells.json"
    drift = None
    if dpath.exists():
        drift = {**read_json(dpath), "_path": str(dpath)}
        problems += [f"dose-response input: {e}" for e in AN.drift_provenance_problems(drift, pre)]
    if problems and not args.allow_deviation:
        for e in problems[:30]:
            log(f"[refuse] {e}")
        log(f"{len(problems)} deviation(s) from the freeze; pass --allow-deviation to analyse anyway (each one is "
            "recorded in the output, and audit-invalid runs are excluded)")
        return 2
    out = AN.analyze(roots, pre, drift, problems)
    path = Path(args.out) if args.out else roots.results / "analysis" / "stage1.json"
    write_json(path, out)
    log(f"analysis ({'INTERIM ' if out['interim'] else ''}{out['runs']['terminal']}/{out['runs']['frozen']} runs "
        f"terminal; {'as preregistered' if out['as_preregistered'] else f'{len(problems)} deviations'}) -> {path}")
    for fam in ("F1", "F2", "F3"):
        for m, r in out[fam]["tests"].items():
            ci = r["t_ci"] or [float("nan")] * 2
            log(f"   {fam} {m}: n={r['n']} mean={r['mean']:.4g} CI=[{ci[0]:.4g}, {ci[1]:.4g}] p={r['p']:.3g} "
                f"p_holm={r['p_holm']:.3g}" + (" *" if r["significant"] else "")
                + (f" equiv={r['ci_inside_pm_equiv']}" if "ci_inside_pm_equiv" in r else ""))
    return 0


def main(argv=None) -> int:
    global LOG_FILE
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--max-jobs", type=int, default=32, help="concurrent training processes (executor cap applies)")
    common.add_argument("--workers", type=int, default=16, help="processes for the offline checkpoint analyses")
    common.add_argument("--configs-root", default=str(CONFIGS))
    common.add_argument("--results-root", default=str(RESULTS))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pilot", parents=[common])
    p.add_argument("--fallback-task", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--retry-errors", action="store_true")
    g_ = sub.add_parser("gates", parents=[common])
    g_.add_argument("--out", default=None, help="write gates.json + gate_checkpoints.json to this directory only")
    f = sub.add_parser("freeze", parents=[common])
    f.add_argument("--force-refreeze", action="store_true")
    c = sub.add_parser("confirm", parents=[common])
    c.add_argument("--layers", default=None, help="comma list of blocks (np_A,np_B,np_C,np_V)")
    c.add_argument("--dry-run", action="store_true")
    c.add_argument("--retry-errors", action="store_true")
    c.add_argument("--verbose", action="store_true", help="dry run: list every run id")
    sub.add_parser("status", parents=[common])
    d = sub.add_parser("drift", parents=[common])
    d.add_argument("--glob", default=None, help="run-dir glob under <results>/runs (default: the frozen manifest)")
    d.add_argument("--names", default=None)
    d.add_argument("--seeds-per-cell", type=int, default=None)
    d.add_argument("--out", default=None)
    a_ = sub.add_parser("analyze", parents=[common])
    a_.add_argument("--allow-deviation", action="store_true")
    a_.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    roots = Roots(Path(args.configs_root).resolve(), Path(args.results_root).resolve())
    for p_, old in ((roots.configs, ROOT / "configs" / "followup"), (roots.results, ROOT / "results" / "followup")):
        if p_ == old.resolve() or old.resolve() in p_.parents:
            log(f"[refuse] {p_} is inside the follow-up phase; NP roots must be separate")
            return 2
    if args.cmd not in ("status",) and not getattr(args, "dry_run", False):   # read-only commands leave no trace
        (roots.results / "logs").mkdir(parents=True, exist_ok=True)
        LOG_FILE = roots.results / "logs" / "run_next.log"
    M = load_np_matrix(roots.matrix)
    log(f"{args.cmd}: configs {roots.configs}, results {roots.results}")
    return {"pilot": cmd_pilot, "gates": cmd_gates, "freeze": cmd_freeze, "confirm": cmd_confirm,
            "status": cmd_status, "drift": cmd_drift, "analyze": cmd_analyze}[args.cmd](args, M, roots)


if __name__ == "__main__":
    sys.exit(main())
