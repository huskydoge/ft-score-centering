"""Freeze of the next phase (DESIGN.md section 4, "Freeze") and the checks every confirm repeats.

preregistration.json records, before any Stage 1 run starts: sha256 of DESIGN.md, experiment_matrix.yaml,
gates.json and pilot_resolutions.json; the training-code hash every NP run must use; the sha256 of every file of
the Stage 1 analysis code (ANALYSIS_CODE: the section 5 procedure in sc_rl.next_phase.analyze and what it calls);
versions; the gate outcomes (W choice, K, c = 1 cap), the cell table with labels and reasons; seeds; F1 / F2 / F3
membership (exploratory cells excluded); endpoints and analysis; the budget used at freeze; the user's
authorisation.  run_manifest.json lists every Stage 1 run (spec, budget block, priority, config hash, cell, arm,
label); its canonical-content sha256 is in the preregistration, and each file has a .sha256 sidecar.  Byte copies
of the four frozen inputs and of the gate checkpoint rows are kept in <configs>/frozen_inputs/.

Checks at launch: the driver runs verify() before every Stage 1 launch (sc_rl.followup.schedule.execute
preflight); in the child, sc_rl.next_phase.runner refuses if the training code differs from the frozen hash and
sc_rl.followup.runner.frozen_problem if the run's config hash differs from the manifest.  Afterwards `status` and
`analyze` audit every run's recorded code / config hash (sc_rl.next_phase.analyze.run_audit).  The training-code
hash gates training; the analysis-code hashes gate only the claim that `analyze` ran the preregistered procedure.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from ..followup.config import followup_code_hash
from ..followup.schedule import budget_state, status
from ..utils import read_json, sha256_file, sha256_obj, version_info, write_json
from .plan import (Roots, cell_table, confirm_plan, families, manifest_row, pilot_plan, plan_summary, planned_from_row,
                   seeds_of)

PKG = Path(__file__).resolve().parents[1]
# Files whose code computes the Stage 1 numbers (DESIGN.md section 5): the analysis itself, its statistics, the
# dose-response x (drift split on load_diag) and the run-file readers.  The driver script only dispatches (it
# passes roots and flags; every analysis parameter is read from the preregistration).
ANALYSIS_CODE = ("next_phase/analyze.py", "next_phase/stats.py", "next_phase/drift.py", "followup/analysis.py",
                 "followup/diagnose.py", "analysis.py")
FROZEN_COPIES = "frozen_inputs"

USER_REQUEST = ("This repo contains some experiment about score centering in traditional rl tasks. Get yourself "
                "familiar with the progress and continue to reach some solid clear conclusion about sc - whether it's "
                "effective? When it'll be effective? Why it'll be effective or not. Continue the experiments and no "
                "limitation on resources.")
USER_AUTHORISATION = {"date": "2026-11-06", "summary": "continue the experiments ... no limitation on resources",
                      "verbatim": USER_REQUEST,
                      "effect": "lifts the resource sign-off asked for in SC_NEXT_PHASE_DECISION.md section 6; the "
                                "NP budget caps in experiment_matrix.yaml are set far above the plan"}


def frozen_inputs(roots: Roots) -> dict:
    return {"DESIGN.md": roots.design, "experiment_matrix.yaml": roots.matrix, "gates.json": roots.gates,
            "pilot_resolutions.json": roots.resolutions}


def analysis_code_hashes() -> dict:
    """{relative path: sha256} of ANALYSIS_CODE ("<missing>" for an absent file)."""
    return {rel: sha256_file(PKG / rel) if (PKG / rel).exists() else "<missing>" for rel in ANALYSIS_CODE}


def analysis_code_changes(pre: dict) -> list[str]:
    """Files of the analysis code that differ from the preregistration (all of them if it predates the field)."""
    frozen = pre.get("analysis_code")
    if not frozen:
        return ["preregistration has no analysis-code hashes"]
    now = analysis_code_hashes()
    return sorted(rel for rel in set(frozen) | set(now) if frozen.get(rel) != now.get(rel))


def endpoints(M: dict) -> dict:
    np_, an = M["next_phase"], M["analysis"]
    return {
        "primary": "undiscounted stochastic-policy eval-return AUC over env steps / N: step 0, after calibration, "
                   "each 10 % of N, final (12 points); trapezoid at the actual eval steps on [0, N] "
                   "(sc_rl.followup.analysis.auc); NaN unless the run completed",
        "effect": "per seed d = AUC(SC-on) - AUC(SC-off) on complete pairs",
        "test": f"two-sided Monte Carlo sign-flip on mean d, {an['signflip']['flips']} flips, numpy default_rng("
                f"{an['signflip']['seed']}), p = (1 + #{{|T*| >= |T|}}) / (1 + B), MC SE reported "
                "(sc_rl.next_phase.stats.sign_flip_mc)",
        "intervals": f"95 % paired t; percentile bootstrap ({an['bootstrap_resamples']} resamples, seed 0)",
        "equivalence": np_["equivalence"],
        "procedure": "sc_rl.next_phase.analyze.analyze (`run_next.py analyze`); its code and everything it calls "
                     "for numbers is hashed in `analysis_code`",
        "F1": "Holm over the confirmatory primary cells: Lunar equivalence if CI in +-equiv; Hopper equivalence if "
              "CI in +-equiv, large-effect exclusion if CI in +-large (CI = 95 % paired t; significant = Holm-"
              "adjusted p < 0.05; Holm over the frozen family size, a member without an evaluable test enters as "
              "p = 1)",
        "F2": "Holm over the confirmatory interactions d(a) - d(b), per seed on the seeds both cells share",
        "F3": "Holm over the confirmatory other simple effects",
        "practical": "arm a - arm b on shared seeds, CI only (no tests)",
        "dose_response": {**np_["dose_response"],
                          "x": "signed sqrt of pooled S on the SC-off arm (diag_050, diag_090, first 10 seeds)",
                          "y": "mean d / delta_task", "report": "Spearman across all cells, scatter, variance ratio "
                          "sum noise_var(SC) / sum noise_var(off) per cell; prediction |y| grows with x, x ~ 0 -> y ~ 0",
                          "status": "descriptive, pre-registered"},
        "secondary": {"metrics": an["secondary_metrics"], "unstable": "final improvement over J_rand < 1/2 of the "
                      "best interval-eval improvement (sc_rl.next_phase.stats.unstable)", "inference": "CI only"},
        "failures": "complete pairs only, per-arm failure counts; sensitivity: rank test with failed runs at the worst "
                    "rank (sc_rl.next_phase.stats.worst_rank_test)",
        "labels": "a cell that failed G1 or G2 (or has no pilot) is exploratory: CIs only, excluded from F1-F3, "
                  "Holm re-sized",
        "readings": "DESIGN.md section 5 (allowed readings)"}


def _write(path, obj) -> None:
    write_json(path, obj)
    path.with_suffix(".sha256").write_text(f"{sha256_file(path)}  {path.name}\n")


def freeze_problems(M: dict, roots: Roots, gates: dict, res: dict) -> list[str]:
    """Why the gates cannot be frozen yet (empty list: they can).

    The gates must describe exactly the recipe Stage 1 will run: the matrix, DESIGN.md and pilot_resolutions.json
    are unchanged since the gates were computed; the pilot set re-planned from them is the set the gates read;
    every pilot ran the configuration that plan gives (config hash) on the current training code, and is still in
    the state the gates saw; the checkpoint rows are unchanged."""
    errs = []
    if not gates.get("complete"):
        errs += [f"gates incomplete: {p}" for p in gates.get("pending", ["(no detail)"])[:20]]
    if gates.get("matrix_sha256") != sha256_file(roots.matrix):
        errs.append("experiment_matrix.yaml changed since the gates were computed")
    if gates.get("design_sha256") != sha256_file(roots.design):
        errs.append("DESIGN.md changed since the gates were computed")
    if gates.get("resolutions_sha256") != sha256_file(roots.resolutions):
        errs.append("pilot_resolutions.json changed since the gates were computed (or gates.json predates the check)")
    planned = {r.spec.run_id: r for r in pilot_plan(M, res, tuple(gates.get("fallback_tasks_run", [])))}
    seen = gates.get("pilot_states", {})
    if set(planned) != set(seen):
        errs.append(f"the current pilot plan ({len(planned)} runs) is not the pilot set the gates read ({len(seen)}): "
                    f"e.g. {sorted(set(planned) ^ set(seen))[:3]}")
    now = followup_code_hash()
    for rid in sorted(set(planned) & set(seen)):
        mf = roots.results / "runs" / rid / "manifest.json"
        m = read_json(mf) if mf.exists() else {}
        h = m.get("code_hash")
        if h != now:
            errs.append(f"pilot {rid} used training code {h}, current {now}: every NP run must share one code hash")
        if m.get("config_hash") != planned[rid].config_hash:
            errs.append(f"pilot {rid} ran a config other than the current plan's (config hash "
                        f"{m.get('config_hash')} vs {planned[rid].config_hash}): the gates would not describe Stage 1")
        if status(roots.results, rid) != seen[rid]:
            errs.append(f"pilot {rid} is {status(roots.results, rid)} now, {seen[rid]} when the gates ran")
    rf = gates.get("checkpoint_rows_file")
    try:
        if not rf or sha256_file(rf) != gates.get("checkpoint_rows_sha256"):
            errs.append("gate checkpoint rows file missing or changed since the gates were computed")
    except FileNotFoundError:
        errs.append("gate checkpoint rows file missing")
    return errs


def build(M: dict, roots: Roots, res: dict, gates: dict) -> tuple[dict, dict, list]:
    cells = cell_table(M, gates["resolved"])
    runs = confirm_plan(M, res, cells)
    fam = families(M, cells)
    man = {"scope": "next_phase", "n_runs": len(runs), "runs": [manifest_row(r) for r in runs],
           "nominal_total": sum(r.nominal for r in runs), "max_overshoot_total": sum(r.max_batch for r in runs),
           "by_block": plan_summary(runs)["by_block"]}
    np_ = M["next_phase"]
    pre = {"scope": "next_phase", "frozen_unix": time.time(),
           "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "user_authorisation": USER_AUTHORISATION,
           "files": {n: {"path": str(p), "sha256": sha256_file(p)} for n, p in frozen_inputs(roots).items()},
           "code_hash": followup_code_hash(), "analysis_code": analysis_code_hashes(),
           "frozen_input_copies": str(roots.configs / FROZEN_COPIES), "versions": version_info(),
           "pilot_run_code_hashes": gates["pilot_code_hashes"],
           "gates": {"resolved": gates["resolved"], "G1_tasks": gates["G1"]["tasks"],
                     "G2": gates["G2"]["tasks"], "G3": gates["G3"]["rows"], "fallback_tasks_run": gates["fallback_tasks_run"]},
           "W_choice": {t: {k: v[k] for k in ("W", "W_passed", "W_status")} for t, v in gates["resolved"]["tasks"].items()},
           "K": {c["cell"]: {"K": c["K"], "flagged": c["K_flagged"]} for c in cells if c["K"] is not None},
           "cells": [{k: v for k, v in c.items() if k not in ("layer_index", "cell_index")} for c in cells],
           "seeds": {"pilot": seeds_of(M, np_["pilots"]["seeds"]),
                     **{f"{lay['name']}/{lay['task']}/p{lay['priority']}": seeds_of(M, lay["seeds"]) for lay in np_["layers"]}},
           "families": fam, "endpoints": endpoints(M), "analysis": M["analysis"],
           "reference": np_["reference"], "budget": M["budget"], "budget_used_at_freeze": budget_state(M, roots.results),
           "run_counts": plan_summary(runs)}
    pre["run_manifest_sha256_of_content"] = sha256_obj(man)
    return pre, man, runs


def freeze(M: dict, roots: Roots, res: dict, force: bool = False, log=print) -> int:
    if not roots.gates.exists():
        log("[refuse] gates.json missing: run the gates first")
        return 2
    gates = read_json(roots.gates)
    errs = freeze_problems(M, roots, gates, res)
    if errs:
        for e in errs:
            log(f"[refuse] {e}")
        return 2
    pre, man, runs = build(M, roots, res, gates)
    started = [r.spec.run_id for r in runs if status(roots.results, r.spec.run_id) is not None]
    if started:
        log(f"[refuse] {len(started)} runs of this plan already started, e.g. {started[:2]}")
        return 2
    if roots.prereg.exists() or roots.manifest.exists():
        if not force:
            log("[refuse] already frozen (use --force-refreeze only before any confirm run)")
            return 2
        old = read_json(roots.manifest)["runs"] if roots.manifest.exists() else []
        st = [r["run_id"] for r in old if status(roots.results, r["run_id"]) is not None]
        if st:
            log(f"[refuse] {len(st)} runs of the existing manifest already started, e.g. {st[:2]}; never refreeze")
            return 2
        log("[force-refreeze] no run of the existing manifest has started; overwriting")
    cp = roots.configs / FROZEN_COPIES          # byte copies: a frozen input overwritten later can be restored
    cp.mkdir(parents=True, exist_ok=True)
    for n, p in {**frozen_inputs(roots), "gate_checkpoints.json": Path(gates["checkpoint_rows_file"])}.items():
        shutil.copyfile(p, cp / n)
    _write(roots.prereg, pre)
    _write(roots.manifest, man)
    ex = [c["cell"] for c in pre["cells"] if c["label"] == "exploratory"]
    log(f"frozen next phase: {man['n_runs']} runs, {man['nominal_total'] / 1e6:.0f}M nominal; "
        f"W {pre['W_choice']}; exploratory cells {ex or 'none'}; F1 {pre['families']['F1']['holm_size']} "
        f"F2 {pre['families']['F2']['holm_size']} F3 {pre['families']['F3']['holm_size']}")
    return 0


def verify(roots: Roots) -> list[str]:
    """Every hash the confirm stage depends on: files vs sidecars, manifest content vs preregistration, frozen
    inputs vs their recorded sha256, training code vs the frozen code hash."""
    errs = []
    for f in (roots.prereg, roots.manifest):
        h = f.with_suffix(".sha256")
        if not f.exists() or not h.exists() or h.read_text().split()[0] != sha256_file(f):
            errs.append(f"{f.name}: missing or sha256 sidecar mismatch")
    if errs:
        return errs
    pre, man = read_json(roots.prereg), read_json(roots.manifest)
    if sha256_obj(man) != pre["run_manifest_sha256_of_content"]:
        errs.append("run manifest content does not match the preregistration")
    for n, p in frozen_inputs(roots).items():
        if not p.exists() or sha256_file(p) != pre["files"][n]["sha256"]:
            c = roots.configs / FROZEN_COPIES / n
            ok = c.exists() and sha256_file(c) == pre["files"][n]["sha256"]
            errs.append(f"{n} changed since freeze" + (f" (the frozen bytes are in {c}; copy them back)" if ok else ""))
    if pre["code_hash"] != followup_code_hash():
        errs.append(f"training code changed since freeze ({pre['code_hash']} -> {followup_code_hash()})")
    return errs


def frozen_runs(roots: Roots) -> list:
    return [planned_from_row(r) for r in read_json(roots.manifest)["runs"]]
