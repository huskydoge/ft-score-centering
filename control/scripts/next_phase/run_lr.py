#!/usr/bin/env python
"""NP conditional lr follow-up driver (configs/next_phase_lr/LR_DESIGN.md; sc_rl.next_phase.lr_followup).

  init [--source-matrix P] [--source-resolutions P]
        generate <configs>/experiment_matrix.yaml once from the NP matrix (refuses if it exists) and copy
        pilot_resolutions.json; prints the Stage 1 recipe identity check.  Writes nothing under <results>.
  pilot [--dry-run] [--retry-errors] [--retry-censored] [--skip-stage1-identity] [--verbose]
        Stage L0: lr grid x {tis_gae, tis_gae_sc} x seeds 0-9 (block pilot_stress, tuning eval seeds, full length,
        pilot eval).  Refuses unless the matrix check holds: the Stage 1 recipe identity (as at freeze) and the
        matrix equals its generation from the NP matrix (no edit after init); --skip-stage1-identity waives it for
        shrunk smoke matrices (recorded in each pilot manifest; a dry run only warns).  Children run through
        sc_rl.next_phase.runner with frozen_code_hash = the NP training-code hash; the driver re-checks the code,
        the matrix and the resolutions before every launch.  Refused once frozen.
  select [--errors-as-failures]
        the per-arm selection table and lr* -> <configs>/selection.json.  Refuses unless every pilot is complete or
        numerical_failure on the frozen code with its planned config (--errors-as-failures: an `error` run that ran
        the right code counts as a failure, i.e. AUC = J_random, and is recorded; a budget_censored pilot never ran
        and always blocks: `pilot --retry-censored` after fixing the budget cause).  Refused once frozen.
  freeze [--force-refreeze] [--skip-stage1-identity]
        preregistration.json + run_manifest.json (+ .sha256, + byte copies in <configs>/frozen_inputs/).  Recomputes
        the selection (must equal selection.json) and the Stage 1 recipe identity (must hold; the skip flag is for
        shrunk smoke matrices and is recorded as a deviation).  Refuses once any confirm run started.
  confirm [--dry-run] [--retry-errors] [--retry-censored] [--verbose]
        Stage L1: verify every frozen hash, then the 400 frozen runs (seeds 500-699, block np_lr); each seed's
        SC-off / SC-on runs are adjacent and admitted as one pair (lr_followup.lr_pairing); verify is repeated
        before every launch and the child refuses on a training-code change.  SIGTERM / SIGHUP stop cleanly.
  status                     pilot / confirm counts by arm, lr and state; selection; verify; run audit
  analyze [--allow-deviation] [--out PATH]
        the pre-registered L1 analysis -> <results>/analysis/lr_followup.json.  Refuses if a frozen file, the
        analysis code or a run's recorded code / config hash differs from the freeze, unless --allow-deviation
        (every deviation is then listed in the output).
Common flags (after the subcommand): --max-jobs 8 (training processes; NP Stage 1 uses 32 of the 40 cores),
--configs-root, --results-root (scratch copies for smoke tests).  Run ids are stable: re-invoking resumes.
"""

from __future__ import annotations

import argparse
import contextlib
import signal
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sc_rl.followup.config import followup_code_hash  # noqa: E402
from sc_rl.followup.schedule import budget_state, execute, status, to_execute  # noqa: E402
from sc_rl.next_phase import lr_followup as LR  # noqa: E402
from sc_rl.utils import read_json, sha256_file, write_json  # noqa: E402

LOG_FILE: Path | None = None
NP_RUNNER = "sc_rl.next_phase.runner"


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if LOG_FILE is not None:
        with open(LOG_FILE, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d')} {line}\n")


@contextlib.contextmanager
def signals_exit():
    """SIGTERM / SIGHUP raise SystemExit while the executor runs, so its cleanup terminates and waits for every
    child (as in scripts/next_phase/run_next.py).  A signal ignored on entry (SIGHUP under nohup) stays ignored."""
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


def run_block(runs, M, roots, args, extra: dict, preflight=None, pair=None) -> dict:
    # retry_censored re-admits only budget-censored runs that never started (schedule.to_execute)
    todo, skipped = to_execute(runs, roots.results, retry_errors=getattr(args, "retry_errors", False),
                               retry_censored=getattr(args, "retry_censored", False))
    for why, n in sorted(Counter(w for _, w in skipped).items()):
        log(f"[skip] {n} runs: {why}")
    if pair is not None:
        g = LR.groups_of(todo, pair)
        log(f"admission groups: {Counter(len(x) for x in g)} (size 2 = both arms of a seed admitted together)")
    if getattr(args, "dry_run", False):
        st = budget_state(M, roots.results)
        log(f"[dry-run] {len(todo)} runs to launch, {sum(r.nominal for r in todo) / 1e6:.1f}M nominal train steps, "
            f"{sum(r.expected_eval for r in todo) / 1e6:.1f}M expected eval; budget used so far train "
            f"{st['train_total'] / 1e6:.2f}M eval {st['eval_total'] / 1e6:.2f}M")
        for k, n in sorted(Counter((r.budget_block, r.extra["arm"], r.extra["lr"]) for r in todo).items()):
            log(f"   block {k[0]} arm {k[1]} lr {LR.lr_tag(k[2])}: {n}")
        if getattr(args, "verbose", False):
            for r in todo:
                log(f"   {r.spec.run_id}  N={r.nominal}  max_batch={r.max_batch}  block={r.budget_block}")
        return {"dry_run": True, "todo": [r.spec.run_id for r in todo]}
    if not todo:
        log("nothing to launch")
        return {"launched": []}
    with signals_exit():
        out = execute(todo, M, roots.results, roots.configs, extra, max_jobs=args.max_jobs, log=log, runner=NP_RUNNER,
                      preflight=preflight)
    log(f"executor: launched {len(out['launched'])}, finished {Counter(out['finished'].values())}, "
        f"budget-censored {len(out['budget_censored'])}" + (f", orphans watched {len(out['orphans_watched'])}"
                                                            if out["orphans_watched"] else "")
        + (f"; STOPPED: {out['stopped']}" if out["stopped"] else ""))
    return out


def load_res(roots) -> dict:
    if not roots.resolutions.exists():
        raise SystemExit(f"{roots.resolutions} missing: run `init` first")
    return read_json(roots.resolutions)


def cmd_init(args, roots) -> int:
    rc = LR.init(roots, Path(args.source_matrix), Path(args.source_resolutions), log)
    if rc:
        return rc
    M = LR.load_lr_matrix(roots.matrix)
    ident = LR.stage1_identity(M, load_res(roots))
    for arm, a in ident["arms"].items():
        log(f"Stage 1 identity {arm}: {a['lr_run_at_stage1_seed']} vs {a['stage1_run']}: same config hash "
            f"{a['same_config_hash']}, differing keys {a['differing_keys']}; pilot differs in {a['pilot_differing_keys']}")
    log(f"Stage 1 recipe identity: {'ok' if ident['ok'] else ident['problems']}")
    return 0 if ident["ok"] else 3


def cmd_pilot(args, M, roots) -> int:
    if LR.is_frozen(roots):
        log("[refuse] the lr follow-up is frozen: Stage L0 is closed")
        return 2
    want = M["lr_followup"]["training_code_hash"]
    if followup_code_hash() != want:
        log(f"[refuse] training code {followup_code_hash()} differs from the frozen code hash {want}")
        return 2
    res = load_res(roots)
    chk = LR.pilot_matrix_check(M, res)
    waived = False
    if not chk["ok"]:
        for e in chk["problems"][:30]:
            log(f"[{'warn' if args.dry_run or args.skip_stage1_identity else 'refuse'}] {e}")
        if args.skip_stage1_identity:
            waived = True
            log("[waived] --skip-stage1-identity: the pilot runs a matrix that is not the generated Stage 1 np_B "
                "(1, N) recipe (smoke matrices only); recorded in every pilot manifest, and freeze needs the flag too")
        elif not args.dry_run:
            log("the matrix must be the one `init` generated, giving the Stage 1 np_B (1, N) recipe; no pilot "
                "launched (--skip-stage1-identity for shrunk smoke matrices only)")
            return 2
    else:
        log("matrix check: Stage 1 recipe identity ok; the matrix is exactly its generation from the NP matrix")
    runs = LR.pilot_plan(M, res)
    log(f"pilot: {len(runs)} runs ({len(M['lr_followup']['lr_grid'])} lr x 2 arms x "
        f"{len(LR.seeds_of(M, M['lr_followup']['pilot']['seeds']))} seeds)")
    hm, hr = sha256_file(roots.matrix), sha256_file(roots.resolutions)

    def preflight() -> str | None:
        if LR.is_frozen(roots):
            return "the study was frozen during the pilot"
        if followup_code_hash() != want:
            return f"training code {followup_code_hash()} differs from the frozen code hash {want}"
        if sha256_file(roots.matrix) != hm or sha256_file(roots.resolutions) != hr:
            return "experiment_matrix.yaml or pilot_resolutions.json changed during the pilot"
        return None

    extra = {"frozen_code_hash": want, "np_stage": "lr_pilot"}
    if waived:
        extra["matrix_check_waived"] = True
    out = run_block(runs, M, roots, args, extra, preflight)
    return 2 if out.get("stopped") else 0


def cmd_select(args, M, roots) -> int:
    return LR.select(M, roots, load_res(roots), args.errors_as_failures, log)


def cmd_freeze(args, M, roots) -> int:
    return LR.freeze(M, roots, load_res(roots), args.force_refreeze, args.skip_stage1_identity, log)


def cmd_confirm(args, M, roots) -> int:
    errs = LR.verify(roots)
    if errs:
        for e in errs:
            log(f"[refuse] {e}")
        return 2
    runs = LR.frozen_runs(roots)
    pre = read_json(roots.prereg)
    log(f"confirm: {len(runs)} frozen runs; lr*_off {pre['lr_off']:g}, lr*_on {pre['lr_on']:g}")
    ch = LR.analysis_code_changes(pre)
    if ch:
        log(f"[warn] analysis code changed since freeze ({ch}): training is unaffected, but `analyze` will report a "
            "deviation from the preregistered analysis")
    # frozen_code_hash (not code_hash): the trainer merges `extra` into its manifest
    extra = {"frozen_manifest": roots.manifest.name, "preregistration_sha256": sha256_file(roots.prereg),
             "frozen_code_hash": pre["code_hash"], "np_stage": "lr_confirm"}

    def preflight() -> str | None:
        e = LR.verify(roots)
        return "; ".join(e) if e else None

    with LR.lr_pairing() as key:
        out = run_block(runs, M, roots, args, extra, preflight, pair=key)
    if out.get("dry_run"):
        return 0
    launched = set(out.get("launched", []))
    rows = [r for r in read_json(roots.manifest)["runs"] if r["run_id"] in launched]
    au = LR.run_audit(roots.results, pre, rows)
    for k in ("code_hash_mismatch", "config_hash_mismatch"):
        if au[k]:
            log(f"[AUDIT] {len(au[k])} launched runs have a {k.replace('_', ' ')}, e.g. {au[k][:2]}: `analyze` "
                "excludes them")
    return 2 if out.get("stopped") else 0


def cmd_status(args, M, roots) -> int:
    res = read_json(roots.resolutions) if roots.resolutions.exists() else {}
    pil = LR.pilot_plan(M, res)
    by = {}
    for r in pil:
        by.setdefault((r.extra["arm"], r.extra["lr"]), Counter())[status(roots.results, r.spec.run_id)
                                                                  or "not_started"] += 1
    tot = Counter(s for c in by.values() for s in c.elements())
    log(f"pilots: {len(pil)} planned ({dict(tot)})")
    for k, c in sorted(by.items()):
        log(f"   {k[0]} lr {LR.lr_tag(k[1])}: {dict(c)}")
    if roots.selection.exists():
        s = read_json(roots.selection)
        log(f"selection.json: lr*_off {s['lr_off']:g}, lr*_on {s['lr_on']:g} (computed {s['computed_utc']})")
    else:
        sel, errs = LR.compute_selection(M, roots, res)
        log(f"selection: not written ({len(errs)} blocking problems" + (f", e.g. {errs[0]}" if errs else "") + ")")
    if not roots.manifest.exists():
        log("not frozen")
        return 0
    rows = read_json(roots.manifest)["runs"]
    c = {}
    for r in rows:
        c.setdefault(r["lr"]["arm"], Counter())[status(roots.results, r["run_id"]) or "not_started"] += 1
    log(f"frozen L1: {len(rows)} runs; verify: {LR.verify(roots) or 'ok'}")
    for a, cc in sorted(c.items()):
        log(f"   {a}: {dict(cc)}")
    pre = read_json(roots.prereg) if roots.prereg.exists() else None
    if pre:
        au = LR.run_audit(roots.results, pre, rows)
        log(f"run audit: {au['checked']} manifests, code-hash mismatches {len(au['code_hash_mismatch'])}, "
            f"config-hash mismatches {len(au['config_hash_mismatch'])}")
        log(f"analysis code vs freeze: {LR.analysis_code_changes(pre) or 'unchanged'}")
    return 0


def cmd_analyze(args, M, roots) -> int:
    problems, pre = LR.analysis_problems(roots)
    if pre is None:
        for e in problems:
            log(f"[refuse] {e}")
        return 2
    if problems and not args.allow_deviation:
        for e in problems[:30]:
            log(f"[refuse] {e}")
        log(f"{len(problems)} deviation(s) from the freeze; pass --allow-deviation to analyse anyway (each one is "
            "recorded in the output, and audit-invalid runs are excluded)")
        return 2
    out = LR.analyze(roots, pre, problems)
    path = Path(args.out) if args.out else roots.results / "analysis" / "lr_followup.json"
    write_json(path, out)
    p = out["primary"]
    ci = p.get("t_ci") or [float("nan")] * 2
    sf = p.get("sign_flip", {}).get("p", float("nan"))
    log(f"analysis ({'INTERIM ' if out['interim'] else ''}{out['runs']['terminal']}/{out['runs']['frozen']} runs "
        f"terminal; {'as preregistered' if out['as_preregistered'] else f'{len(problems)} deviations'}) -> {path}")
    log(f"   d = AUC(on, {pre['lr_on']:g}) - AUC(off, {pre['lr_off']:g}): n={p['n']} mean={p.get('mean', float('nan')):.4g} "
        f"CI=[{float(ci[0]):.4g}, {float(ci[1]):.4g}] p={float(sf):.3g}; reading: {out['reading']['readings']}")
    return 0


def main(argv=None) -> int:
    global LOG_FILE
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--max-jobs", type=int, default=8, help="concurrent training processes (executor cap applies)")
    common.add_argument("--configs-root", default=str(LR.CONFIGS))
    common.add_argument("--results-root", default=str(LR.RESULTS))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init", parents=[common])
    i.add_argument("--source-matrix", default=str(LR.NP_MATRIX))
    i.add_argument("--source-resolutions", default=str(LR.NP_RESOLUTIONS))
    for name in ("pilot", "confirm"):
        p = sub.add_parser(name, parents=[common])
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--retry-errors", action="store_true")
        p.add_argument("--retry-censored", action="store_true",
                       help="relaunch budget-censored runs that never started (after fixing the budget cause)")
        p.add_argument("--verbose", action="store_true", help="dry run: list every run id")
        if name == "pilot":
            p.add_argument("--skip-stage1-identity", action="store_true",
                           help="smoke matrices only: run although the matrix check fails (recorded)")
    s = sub.add_parser("select", parents=[common])
    s.add_argument("--errors-as-failures", action="store_true")
    f = sub.add_parser("freeze", parents=[common])
    f.add_argument("--force-refreeze", action="store_true")
    f.add_argument("--skip-stage1-identity", action="store_true", help="smoke matrices only (recorded deviation)")
    sub.add_parser("status", parents=[common])
    a = sub.add_parser("analyze", parents=[common])
    a.add_argument("--allow-deviation", action="store_true")
    a.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    roots = LR.LRRoots(Path(args.configs_root).resolve(), Path(args.results_root).resolve())
    for p_, others in ((roots.configs, ("configs/followup", "configs/next_phase")),
                       (roots.results, ("results/followup", "results/next_phase"))):
        for o in others:
            old = (ROOT / o).resolve()
            if p_ == old or old in p_.parents:
                log(f"[refuse] {p_} is inside {o}; the lr follow-up roots must be separate")
                return 2
    if args.cmd not in ("init", "status") and not getattr(args, "dry_run", False):   # read-only: leave no trace
        (roots.results / "logs").mkdir(parents=True, exist_ok=True)
        LOG_FILE = roots.results / "logs" / "run_lr.log"
    log(f"{args.cmd}: configs {roots.configs}, results {roots.results}")
    if args.cmd == "init":
        return cmd_init(args, roots)
    M = LR.load_lr_matrix(roots.matrix)
    return {"pilot": cmd_pilot, "select": cmd_select, "freeze": cmd_freeze, "confirm": cmd_confirm,
            "status": cmd_status, "analyze": cmd_analyze}[args.cmd](args, M, roots)


if __name__ == "__main__":
    sys.exit(main())
