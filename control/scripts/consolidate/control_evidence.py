#!/usr/bin/env python
"""Consolidated control evidence (LunarLander-v3 / Hopper-v5) of the NP study, its lr follow-up, X1, X2, X3 and X4.

Read-only and recomputed from RAW run files (manifest.json, status.json, eval.jsonl): every run is read with
sc_rl.followup.analysis.load / summarize (the frozen AUC, finals, return at 50 %), instability is
sc_rl.next_phase.stats.unstable (DESIGN.md section 5: "final improvement over J_rand < 1/2 of the best interval-eval
improvement"), and every paired summary is sc_rl.next_phase.stats.summarize with the frozen test / interval settings
of configs/next_phase/preregistration.json `analysis` (MC sign-flip 10^6 flips, rng seed 12345; 95 % paired t;
percentile bootstrap 20000 resamples, seed 0).

One scale: every effect in undiscounted-return units (AUC, final stochastic return, deterministic final return,
return at 50 %) is also given as d_pct = 100 d / G_task, with G_task = median fresh-PPO AUC - J_random
(configs/followup/fresh_gate.json) = 20 delta.  Arm scores: 100 (value - J_random) / G_task.  Discounted AUC is a
different unit and is kept raw only.

Evidence labels ([C] [D] [P] [E] [PH]) follow SC_CONCLUSIONS.md and are derived per cell and per endpoint from the
design documents (see LABEL_RULES below; each label carries its justification and source document).

X4 (configs/next_phase_x4/X4_DESIGN.md, pre-registered follow-up [P], seeds 1000-1039, confirm eval) is read from
results/next_phase_x4/runs: cells x4.H1/H2/H3 (Holm family X4 of fixed size 3; < 3 complete pairs -> not evaluable,
p = 1) and x4.S1 (sensitivity, unadjusted p), per-arm entries (x4.arms), the within-seed Lunar SC-off lr contrasts and
the Welch contrasts of the design ([D]), lr_tables.*.x4_rows, speed_vs_final rows, readings and the 'usable range'
conditions (x4.*).  Every X4 run is audited against configs/next_phase_x4/x4_manifest.json.  While any X4 run is not
terminal, every X4 entry carries interim = true and control_tables.md opens with an INTERIM banner.  The X4 numbers
are cross-checked against the frozen analyze_x4.py output (--x4-results) when it exists; entries computed from a
different set of terminal runs are skipped, not compared.

Outputs (under --out): control_cells.json (schema control_evidence_v1), control_tables.md, control_forest.png/.pdf.

Usage: OMP_NUM_THREADS=1 .venv/bin/python scripts/consolidate/control_evidence.py --out results/consolidated
       [--x4-results results/next_phase_x4/analysis/x4.json] [--require-x4-complete]
  --require-x4-complete: exit 3 and write nothing unless all 240 X4 runs are terminal and the X4 analysis JSON exists,
  is not interim and cross-checks cleanly (use for the final consolidation).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats as sst

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sc_rl.followup.analysis import load, summarize as run_summary  # noqa: E402
from sc_rl.next_phase import stats as ST  # noqa: E402

SCHEMA = "control_evidence_v1"
ENDPOINTS = ("undisc_auc", "final_return", "det_final_return", "return_at_50pct", "disc_auc")
RETURN_UNIT = ("undisc_auc", "final_return", "det_final_return", "return_at_50pct")   # normalised by G_task
EXTRA = ("return_at_10pct",)                    # loaded only for the X3 cross-check
TERMINAL_FAIL = ("numerical_failure", "error", "budget_censored")
TOL = 1e-6

PRE = ROOT / "configs/next_phase/preregistration.json"
FRESH = ROOT / "configs/followup/fresh_gate.json"
NP_MAN = ROOT / "configs/next_phase/run_manifest.json"
LR_MAN = ROOT / "configs/next_phase_lr/run_manifest.json"
LR_PRE = ROOT / "configs/next_phase_lr/preregistration.json"
X1_MAN = ROOT / "configs/next_phase_x/x1_manifest.json"
X3_MAN = ROOT / "configs/next_phase_x3/x3_manifest.json"

R_NP = "results/next_phase/runs"
R_LR = "results/next_phase_lr/runs"
R_X1 = "results/next_phase_x/runs"
R_X2 = "results/next_phase_x2/runs"
R_X3 = "results/next_phase_x3/runs"

R_X4 = "results/next_phase_x4/runs"
X4_MAN = ROOT / "configs/next_phase_x4/x4_manifest.json"
X4_MAN_SHA = ROOT / "configs/next_phase_x4/x4_manifest.sha256"
X4_RESULTS = "results/next_phase_x4/analysis/x4.json"       # written by the frozen scripts/next_phase/analyze_x4.py

STORED = {
    "stage1": "results/next_phase/analysis/stage1.json",
    "lr_followup": "results/next_phase_lr/analysis/lr_followup.json",
    "x1": "results/next_phase_x/analysis/x1.json",
    "x3": "results/next_phase_x3/analysis/x3.json",
    "hopper_lr_paired": "results/next_phase_x2/hopper_lr_paired.json",
    "x2_lr_table": "results/next_phase_x2/x2_lr_table.json",
    "timecourse": "results/next_phase/stage2/timecourse.json",
}

UNSTABLE_DEF = ("sc_rl.next_phase.stats.unstable(evals, J_random): a complete run is unstable iff its final-eval "
                "improvement over J_random is < 1/2 of its best interval-eval improvement (never unstable if it never "
                "improved; None without a final or interval eval). DESIGN.md section 5 'Secondary endpoints'; "
                "preregistration.json endpoints.secondary.unstable; applied per run exactly as "
                "sc_rl.next_phase.analyze.collect (complete, audit-valid runs only).")


# ----------------------------------------------------------------------------------------------------------- utils
def rd(path) -> dict:
    with open(ROOT / path) as f:
        return json.load(f)


def num(v) -> float:
    if v is None:
        return float("nan")
    if isinstance(v, str):
        return float(v)
    return float(v)


def clean(o):
    """JSON-safe copy: non-finite floats -> None, numpy scalars -> python, tuple -> list, int keys -> str."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def fail(msg: str, code: int = 3):
    print(f"FAIL: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(code)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pct(x: float, G: float) -> float:
    return 100.0 * x / G if x is not None and math.isfinite(x) else float("nan")


def score(v: float, J: float, G: float) -> float:
    return 100.0 * (v - J) / G if math.isfinite(v) else float("nan")


def direction(ci) -> str:
    """'+' if the CI lies above 0, '-' if below, '0' if it contains 0, '?' if missing."""
    if ci is None or any(c is None or not math.isfinite(c) for c in ci):
        return "?"
    lo, hi = ci
    return "+" if lo > 0 else "-" if hi < 0 else "0"


def welch(a, b) -> dict:
    """Unpaired Welch 95 % CI of mean(a) - mean(b) over finite values (as scripts/next_phase/analyze_x1/x3.py)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = float(sst.t.ppf(0.975, df) * se)
    m = float(a.mean() - b.mean())
    return {"diff": m, "ci": [m - h, m + h], "se": se, "df": df, "n_a": int(len(a)), "n_b": int(len(b))}


def lr_tag(lr: float) -> str:
    return {2.5e-4: "2.5e-4", 5e-4: "5e-4", 1e-3: "1e-3", 2e-3: "2e-3", 4e-3: "4e-3", 8e-3: "8e-3"}[lr]


# ----------------------------------------------------------------------------------------------- pool work units
def _read_json_or_none(p: Path):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def load_run(args) -> dict:
    """One run dir -> status, provenance and the per-run metrics (NaN unless complete)."""
    path, J = args
    p = ROOT / path
    out = {"path": path, "run_id": Path(path).name, "exists": p.exists()}
    if not p.exists():
        out["status"] = "missing"
        return out
    if path.startswith(R_X4 + "/"):
        # X4 runs may still be training: read status first and only load the eval log of a complete run (a
        # running run's eval.jsonl may end in a partly written line).  Record the recomputed config hash for the
        # X4 audit (sc_rl.utils.sha256_obj(manifest['config']), as analyze_x4.audit_problem).
        from sc_rl.utils import sha256_obj

        st = _read_json_or_none(p / "status.json")
        state = (st or {}).get("state") or "no_status"
        if state != "complete":
            man = _read_json_or_none(p / "manifest.json") or {}
            run = {"run_id": p.name, "status": state, "manifest": man, "evals": []}
        else:
            run = load(p)
        man = run["manifest"] or {}
        out["config_hash_recomputed"] = sha256_obj(man["config"]) if "config" in man else None
    else:
        run = load(p)
    man = run["manifest"] or {}
    cfg = man.get("config", {})
    ev = cfg.get("eval", {})
    out.update({"status": run["status"], "code_hash": man.get("code_hash"), "config_hash": man.get("config_hash"),
                "method": (man.get("run") or {}).get("method"), "seed": (man.get("run") or {}).get("seed"),
                "actor_lr": cfg.get("actor_lr"), "aux_k": cfg.get("aux_k"), "action": cfg.get("action"),
                "critic_epochs": cfg.get("critic_epochs"), "tis_cap": cfg.get("tis_cap"),
                "nominal_steps": cfg.get("nominal_steps"), "eval_episodes": ev.get("episodes"),
                "final_episodes": ev.get("final_episodes"), "det_final_episodes": ev.get("det_final_episodes"),
                "final_eval_seed0": (cfg.get("final_eval_env_seeds") or [None])[0]})
    s = run_summary(run)
    for k in ENDPOINTS + EXTRA:
        out[k] = float(s.get(k, float("nan")))
    out["tags"] = sorted({e["tag"] for e in run["evals"]})
    u = ST.unstable(run["evals"], J) if run["status"] == "complete" else None
    out["unstable"] = None if u is None else bool(u)
    return out


def summ_job(args):
    """ST.summarize on a seed-ordered list (the order fixes the bootstrap and sign-flip draws)."""
    key, d, kw = args
    s = ST.summarize(np.asarray(d, float), **kw)
    if 0 < len(d) <= 20:
        s["sign_flip_exact_p"] = ST.sign_flip_exact(np.asarray(d, float))
    return key, s


# ------------------------------------------------------------------------------------------------ cell catalogue
def stage1_cells(pre: dict) -> list[dict]:
    tok = {"N": "N", "W": "D1", "Z": "Z"}
    cells = []
    for c in pre["cells"]:
        cid, task, algo = c["cell"], c["task"], c["algo"]
        methods = ("vtrace", "vtrace_sc") if algo == "vtrace" else ("tis_gae", "tis_gae_sc")
        lag, cap, crit = int(c["lag"]), int(round(c["cap"])), c["critic"]
        ktok = f".K{c['K']}" if c["K"] else ""
        pat = f"{R_NP}/fu.{c['layer']}.{task}.{{m}}.L{lag}.c{cap}.{tok[crit]}{ktok}.s{{s}}"
        cells.append({"id": f"np.{cid}", "group": "stage1", "stage1_cell": cid, "task": task, "algo": algo,
                      "lag": lag, "cap": cap, "critic": crit, "critic_run_token": tok[crit],
                      "K": c["K"], "seeds": list(c["seeds"]), "lr_planned": {"off": 1e-3, "on": 1e-3},
                      "off": pat.replace("{m}", methods[0]), "on": pat.replace("{m}", methods[1]),
                      "stage1_label": c["label"], "family": c.get("family"), "reasons": c.get("reasons", []),
                      "layer": c["layer"]})
    return cells


def other_cells() -> list[dict]:
    cells = [{"id": "lr.hopper.tis_gae.L4.c1.N.off5e-4.on1e-3", "group": "lr_confirm", "task": "hopper",
              "algo": "tis_gae", "lag": 4, "cap": 1, "critic": "N", "critic_run_token": "N", "K": 16,
              "seeds": list(range(500, 700)), "lr_planned": {"off": 5e-4, "on": 1e-3},
              "off": f"{R_LR}/fu.np_lr.hopper.tis_gae.L4.c1.N.K16.lr5e-4.s{{s}}",
              "on": f"{R_LR}/fu.np_lr.hopper.tis_gae_sc.L4.c1.N.K16.lr1e-3.s{{s}}"},
             {"id": "x1.hopper.tis_gae.L4.c1.Nplus", "group": "x1", "task": "hopper", "algo": "tis_gae", "lag": 4,
              "cap": 1, "critic": "Nplus", "critic_run_token": "Nplus", "K": 16, "seeds": list(range(700, 800)),
              "lr_planned": {"off": 1e-3, "on": 1e-3},
              "off": f"{R_X1}/fu.np_x1.hopper.tis_gae.L4.c1.Nplus.K16.s{{s}}",
              "on": f"{R_X1}/fu.np_x1.hopper.tis_gae_sc.L4.c1.Nplus.K16.s{{s}}"},
             {"id": "x3a.hopper.tis_gae.L4.c1.N.lr5e-4", "group": "x3a", "task": "hopper", "algo": "tis_gae",
              "lag": 4, "cap": 1, "critic": "N", "critic_run_token": "N", "K": 16, "seeds": list(range(800, 1000)),
              "lr_planned": {"off": 5e-4, "on": 5e-4},
              "off": f"{R_X3}/fu.np_x3.hopper.tis_gae.L4.c1.N.K16.lr5e-4.s{{s}}",
              "on": f"{R_X3}/fu.np_x3.hopper.tis_gae_sc.L4.c1.N.K16.lr5e-4.s{{s}}"}]
    for lr in (2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3):
        t = lr_tag(lr)
        root = R_X2 if lr == 2.5e-4 else R_LR
        cells.append({"id": f"hsweep.hopper.tis_gae.L4.c1.N.lr{t}", "group": "hopper_sweep", "task": "hopper",
                      "algo": "tis_gae", "lag": 4, "cap": 1, "critic": "N", "critic_run_token": "N", "K": 16,
                      "seeds": list(range(10)), "lr_planned": {"off": lr, "on": lr},
                      "source_experiment": "X2" if lr == 2.5e-4 else "lr pilot (Stage L0)",
                      "off": f"{root}/fu.pilot_stress.hopper.tis_gae.L4.c1.N.K16.lr{t}.s{{s}}",
                      "on": f"{root}/fu.pilot_stress.hopper.tis_gae_sc.L4.c1.N.K16.lr{t}.s{{s}}"})
    for lr in (5e-4, 1e-3, 2e-3, 4e-3, 8e-3):
        t = lr_tag(lr)
        cells.append({"id": f"lsweep.lunar.tis_gae.L16.c1.N.lr{t}", "group": "lunar_sweep", "task": "lunar",
                      "algo": "tis_gae", "lag": 16, "cap": 1, "critic": "N", "critic_run_token": "N", "K": None,
                      "seeds": list(range(10)), "lr_planned": {"off": lr, "on": lr}, "source_experiment": "X3b",
                      "off": f"{R_X3}/fu.pilot_stress.lunar.tis_gae.L16.c1.N.lr{t}.s{{s}}",
                      "on": f"{R_X3}/fu.pilot_stress.lunar.tis_gae_sc.L16.c1.N.lr{t}.s{{s}}"})
    return cells


# ------------------------------------------------------------------------------------- X4 (pre-registered follow-up)
X4_SEEDS = list(range(1000, 1040))
X4_FLAG = "large-n X4 (seeds 1000-1039, confirm eval) [P]"
X4_ENDPOINTS = ENDPOINTS + ("return_at_10pct",)       # every X4 endpoint (X4_DESIGN.md 'Secondary endpoints')
X4_ALPHA = 0.05
# arm -> (task, method, SC arm, actor lr, lag, K, run-dir pattern); X4_DESIGN.md 'Runs'
X4_ARMS = {
    "L-off-1e-3": ("lunar", "tis_gae", "off", 1e-3, 16, None, f"{R_X4}/fu.np_x4.lunar.tis_gae.L16.c1.N.lr1e-3.s{{s}}"),
    "L-off-2e-3": ("lunar", "tis_gae", "off", 2e-3, 16, None, f"{R_X4}/fu.np_x4.lunar.tis_gae.L16.c1.N.lr2e-3.s{{s}}"),
    "L-off-4e-3": ("lunar", "tis_gae", "off", 4e-3, 16, None, f"{R_X4}/fu.np_x4.lunar.tis_gae.L16.c1.N.lr4e-3.s{{s}}"),
    "L-on-4e-3": ("lunar", "tis_gae_sc", "on", 4e-3, 16, None,
                  f"{R_X4}/fu.np_x4.lunar.tis_gae_sc.L16.c1.N.lr4e-3.s{{s}}"),
    "H-off-2e-3": ("hopper", "tis_gae", "off", 2e-3, 4, 16,
                   f"{R_X4}/fu.np_x4.hopper.tis_gae.L4.c1.N.K16.lr2e-3.s{{s}}"),
    "H-on-2e-3": ("hopper", "tis_gae_sc", "on", 2e-3, 4, 16,
                  f"{R_X4}/fu.np_x4.hopper.tis_gae_sc.L4.c1.N.K16.lr2e-3.s{{s}}"),
}
# (test, role, on arm, off arm, description); H1-H3 = Holm family X4 (fixed size 3), S1 = sensitivity outside it
X4_TESTS = [
    ("H1", "test", "L-on-4e-3", "L-off-1e-3", "Lunar, each arm at its house-rule lr: on@4e-3 - off@1e-3"),
    ("H2", "test", "L-on-4e-3", "L-off-4e-3", "Lunar, equal high lr: on@4e-3 - off@4e-3"),
    ("H3", "test", "H-on-2e-3", "H-off-2e-3", "Hopper, equal high lr: on@2e-3 - off@2e-3"),
    ("S1", "sensitivity", "L-on-4e-3", "L-off-2e-3", "Lunar sensitivity: on@4e-3 - off@2e-3"),
]
X4_FAMILY = ("H1", "H2", "H3")
# paired within X4 seeds, Lunar SC-off at different lrs (descriptive, CI only); names as analyze_x4.WITHIN
X4_WITHIN = [("lunar_off4e-3_minus_off1e-3", "L-off-4e-3", "L-off-1e-3"),
             ("lunar_off2e-3_minus_off1e-3", "L-off-2e-3", "L-off-1e-3"),
             ("lunar_off4e-3_minus_off2e-3", "L-off-4e-3", "L-off-2e-3")]
X4_WITHIN_KEYS = ("undisc_auc", "final_return", "det_final_return", "unstable")   # as analyze_x4.py
X4_WELCH_KEYS = ("undisc_auc", "final_return", "det_final_return")                # as analyze_x4.py


def x4_cell_id(test: str, on: str, off: str) -> str:
    task, _, _, lr_on, lag, K, _ = X4_ARMS[on]
    lr_off = X4_ARMS[off][3]
    k = f".K{K}" if K else ""
    return f"x4.{test}.{task}.tis_gae.L{lag}.c1.N{k}.on{lr_tag(lr_on)}.off{lr_tag(lr_off)}"


def x4_cells() -> list[dict]:
    cells = []
    for test, role, on, off, desc in X4_TESTS:
        task, _, _, lr_on, lag, K, pat_on = X4_ARMS[on]
        lr_off, pat_off = X4_ARMS[off][3], X4_ARMS[off][6]
        cells.append({"id": x4_cell_id(test, on, off), "group": "x4", "task": task, "algo": "tis_gae", "lag": lag,
                      "cap": 1, "critic": "N", "critic_run_token": "N", "K": K, "seeds": list(X4_SEEDS),
                      "lr_planned": {"off": lr_off, "on": lr_on}, "off": pat_off, "on": pat_on,
                      "source_experiment": "X4 (pre-registered follow-up)",
                      "x4_test": test, "x4_role": role, "x4_arms": {"on": on, "off": off}, "x4_description": desc})
    return cells


X4_CODE = "b3cf11b98b07e996"      # X4_DESIGN.md 'Runs' / analyze_x4.CODE


def x4_audit(runs: dict, invalid: set) -> dict:
    """Audit of every X4 run that has a manifest.json (complete or still running), as analyze_x4.audit_problem:
    recorded code hash == b3cf11b98b07e996 and config hash == the frozen x4_manifest.json row, both the recorded
    manifest config_hash and sc_rl.utils.sha256_obj(manifest['config']).  Mismatching runs join `invalid`
    (excluded).  Also checks the integrity of the frozen X4 files listed in the manifest."""
    man = json.load(open(X4_MAN))
    frozen = {r["run_id"]: r["config_hash"] for r in man["runs"]}
    planned = {Path(v[6].format(s=s)).name for v in X4_ARMS.values() for s in X4_SEEDS}
    sha_file = X4_MAN_SHA.read_text().split()[0] if X4_MAN_SHA.exists() else None
    out = {"frozen_manifest": str(X4_MAN.relative_to(ROOT)), "frozen_code_hash": man.get("code_hash"),
           "expected_code_hash": X4_CODE, "manifest_sha256": sha256(X4_MAN), "manifest_sha256_file": sha_file,
           "manifest_sha256_matches": sha256(X4_MAN) == sha_file,
           "design_sha256_matches": man.get("design_sha256") == sha256(ROOT / D_X4),
           "analysis_sha256_matches": man.get("analysis_sha256") == sha256(ROOT / X4_ANALYSIS),
           "analysis_libs_match": {k: v == sha256(ROOT / k) for k, v in man.get("analysis_libs_sha256", {}).items()},
           "n_manifest_runs": len(frozen), "manifest_run_ids_equal_planned": set(frozen) == planned,
           "checked": 0, "code_hash_mismatch": [], "config_hash_recorded_mismatch": [],
           "config_hash_recomputed_mismatch": [], "not_in_manifest": [], "no_manifest_yet": []}
    for p in sorted(runs):
        if not p.startswith(R_X4 + "/"):
            continue
        r = runs[p]
        if not r["exists"]:
            continue
        if r.get("code_hash") is None:
            out["no_manifest_yet"].append(r["run_id"])
            continue
        out["checked"] += 1
        bad = False
        if r["code_hash"] != X4_CODE:
            out["code_hash_mismatch"].append(r["run_id"])
            bad = True
        want = frozen.get(r["run_id"])
        if want is None:
            out["not_in_manifest"].append(r["run_id"])
            bad = True
        else:
            if r.get("config_hash") != want:
                out["config_hash_recorded_mismatch"].append(r["run_id"])
                bad = True
            if r.get("config_hash_recomputed") != want:
                out["config_hash_recomputed_mismatch"].append(r["run_id"])
                bad = True
        if bad:
            invalid.add(p)
    out["n_invalid"] = sum(len(out[k]) for k in ("code_hash_mismatch", "config_hash_recorded_mismatch",
                                                  "config_hash_recomputed_mismatch", "not_in_manifest"))
    out["note"] = ("every X4 run with a manifest.json is audited (complete or not): recorded code hash == "
                   f"{X4_CODE}; recorded config_hash and sc_rl.utils.sha256_obj(manifest['config']) == the frozen "
                   "configs/next_phase_x4/x4_manifest.json row (analyze_x4.audit_problem); a mismatching run is "
                   "excluded. no_manifest_yet: run directories created but without manifest.json (not started).")
    return out


def worst_rank_x4(runs: dict, invalid: set, c: dict, info: dict) -> dict:
    """Pre-registered failure sensitivity (X4_DESIGN.md 'Failures'; analyze_x4.worst_rank): every seed that is
    complete-and-valid or terminally failed in both arms; a failed run takes the worst value;
    sc_rl.next_phase.stats.worst_rank_test(a = SC-on arm, b = SC-off arm)."""
    def side(arm):
        out = {}
        for s in c["seeds"]:
            p = c[arm].format(s=s)
            r = runs[p]
            if r["status"] == "complete" and p not in invalid:
                out[s] = r["undisc_auc"]
            elif r["status"] in TERMINAL_FAIL:
                out[s] = float("nan")
        return out

    a, b = side("on"), side("off")
    seeds = sorted(set(a) & set(b))
    try:
        return ST.worst_rank_test({s: a[s] for s in seeds}, {s: b[s] for s in seeds})
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def holm_fixed(p: dict) -> dict:
    """Holm over the frozen family size; a member without an evaluable test enters as p = 1 (copy of
    scripts/next_phase/analyze_x4.py holm_fixed, which is frozen)."""
    q = {k: (v if v is not None and math.isfinite(v) else 1.0) for k, v in p.items()}
    order = sorted(q, key=lambda k: q[k])
    m, run, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * q[k]))
        out[k] = run
    return out


def x4_reading(sm: dict | None, p_holm: float, delta: float) -> list[str]:
    """X4_DESIGN.md readings (copy of analyze_x4.reading): benefit / harm (Holm p < 0.05 with the sign of d),
    equivalent (95 % t CI inside +-delta, may co-occur), else inconclusive; fewer than 3 pairs: not evaluable."""
    if sm is None or sm.get("n", 0) < 3:
        return ["not evaluable"]
    lo, hi = sm["t_ci"]
    out = []
    if p_holm < X4_ALPHA and sm["mean"] > 0:
        out.append("benefit")
    if p_holm < X4_ALPHA and sm["mean"] < 0:
        out.append("harm")
    if -delta < lo and hi < delta:
        out.append("equivalent")
    return out or ["inconclusive"]


# --------------------------------------------------------------------------------------------------------- labels
D_NP = "configs/next_phase/DESIGN.md"
D_PRE = "configs/next_phase/preregistration.json"
D_LR = "configs/next_phase_lr/LR_DESIGN.md"
D_X1 = "configs/next_phase_x/X_DESIGN.md"
D_X2 = "configs/next_phase_x2/X2_DESIGN.md"
D_X3 = "configs/next_phase_x3/X3_DESIGN.md"
D_HLP = "scripts/next_phase/hopper_lr_paired.py (docstring) / results/next_phase_x2/hopper_lr_paired.json status"
D_CONC = "SC_CONCLUSIONS.md"
D_X4 = "configs/next_phase_x4/X4_DESIGN.md"
X4_ANALYSIS = "scripts/next_phase/analyze_x4.py"
LR_PRE_REL = "configs/next_phase_lr/preregistration.json"
LR_SEL = "configs/next_phase_lr/selection.json"
LR_PILOT_GRID = (5e-4, 1e-3, 2e-3, 4e-3)      # the frozen lr pilot grid (LR_DESIGN.md); 2.5e-4 is X2's extension
AUC_CONVENTION = (
    "undisc_auc = sc_rl.followup.analysis.auc: trapezoid of the linear interpolant of the eval curve on [0, N] at "
    "the actual eval steps, divided by N; the value at N is interpolated linearly. In every run the last interval "
    "eval lies below N (Hopper e.g. 1,802,679 for N = 2,000,000) and the 'final' record lies past N (e.g. "
    "2,002,567), so the tail segment interpolates between the last interval eval (20 episodes on the confirm "
    "eval, 10 on the tuning eval) and the final eval (100 episodes confirm, 20 tuning). Without the "
    "final record no AUC exists (no interval eval reaches N). Tuning-eval and confirm-eval AUCs therefore differ "
    "slightly in the noise of that tail point; no reported number depends on this choice beyond that.")


def L(label: str, why: str, source: str) -> dict:
    return {"label": label, "why": why, "source": source}


def endpoint_label(cell: dict, ep: str) -> dict:
    """Label of the paired SC-on minus SC-off effect of one endpoint (ep may be 'unstable')."""
    g = cell["group"]
    if g == "stage1":
        if cell["stage1_label"] != "confirmatory":
            return L("E", f"cell failed G1 ({'; '.join(cell['reasons'])}) and is exploratory: CIs only, excluded from "
                          "F1-F3", f"{D_NP} section 4 (G1: 'A cell that fails is still run, as exploratory'); "
                                   f"{D_PRE} cells[].label; {D_CONC} labels ('the Z cells')")
        if ep == "undisc_auc":
            return L("C", f"pre-registered primary endpoint, Holm family {cell['family']}",
                     f"{D_NP} section 5 (F1/F3); {D_PRE} families.{cell['family']}")
        return L("D", "pre-registered secondary endpoint, CI only (no test)",
                 f"{D_NP} section 5 'Secondary endpoints'; {D_PRE} endpoints.secondary")
    if g == "lr_confirm":
        if ep == "undisc_auc":
            return L("P", "pre-registered single lr follow-up test (own family, alpha 0.05)", f"{D_LR} Stage L1")
        return L("P", "pre-registered secondary of the lr follow-up, CI only", f"{D_LR} Stage L1 'Secondary endpoints'")
    if g == "x1":
        if ep == "undisc_auc":
            return L("E", "X1 primary quantity d(N+), specified before the X1 runs", f"{D_X1} Stage X1")
        return L("PH", "X_DESIGN.md names only d(N+) on AUC (plus S, value EV, KL); secondary returns were added in "
                       "the analysis script, not in the design", f"{D_X1} Stage X1; scripts/next_phase/analyze_x1.py")
    if g == "x3a":
        if ep in ("undisc_auc", "final_return", "det_final_return", "return_at_50pct", "disc_auc", "unstable"):
            return L("E", "X3a primary (AUC) or a listed X3a secondary (paired CI only), specified before the runs",
                     f"{D_X3} X3a ('Primary', 'Secondaries')")
    if g == "hopper_sweep":
        return L("PH", "per-lr paired d of the Hopper sweep was added after review (post hoc); only per-arm means are "
                       "pre-specified", f"{D_HLP}; {D_CONC} section 4.1 ('paired d [PH]')")
    if g == "x4":
        t = cell["x4_test"]
        if cell["x4_role"] == "test":
            if ep == "undisc_auc":
                return L("P", f"pre-registered X4 test {t} (primary AUC, two-sided MC sign-flip; Holm over the fixed "
                              "X4 family of 3: H1, H2, H3)",
                         f"{D_X4} 'Endpoints and tests' (Family X4); {X4_ANALYSIS} (frozen)")
            return L("P", f"pre-registered secondary endpoint of X4 test {t}, CI only",
                     f"{D_X4} 'Secondary endpoints, CI only, for H1-H3 and the sensitivity contrast'")
        if ep == "undisc_auc":
            return L("P", "pre-registered X4 sensitivity contrast S1, outside the Holm family (CI plus unadjusted "
                          "sign-flip p)", f"{D_X4} 'Sensitivity (pre-registered, outside the family)'; {X4_ANALYSIS}")
        return L("P", "secondary endpoint of the pre-registered X4 sensitivity contrast S1, CI only",
                 f"{D_X4} 'Secondary endpoints, CI only, for H1-H3 and the sensitivity contrast'")
    if g == "lunar_sweep":
        if ep == "undisc_auc":
            return L("E", "X3b pre-specifies 'mean paired d per lr with a t CI' (AUC)", f"{D_X3} X3b")
        if ep == "unstable":
            return L("PH", "instability was not one of X3b's pre-specified outputs",
                     f"{D_X3} X3b; {D_CONC} section 4.1 ('The instability column [PH]')")
        return L("PH", "X3b pre-specifies final / det final per ARM only; their paired d (and return at 50 %, "
                       "discounted AUC) are not pre-specified", f"{D_X3} X3b")
    raise KeyError((g, ep))


def arm_label(cell: dict, ep: str) -> dict:
    """Label of the per-arm descriptive means of one endpoint."""
    g = cell["group"]
    if g == "hopper_sweep":
        if ep == "undisc_auc":
            if cell["lr_planned"]["off"] in LR_PILOT_GRID:
                return L("P", "pre-registered DESCRIPTIVE output of the lr follow-up: the frozen lr pilot selection "
                              "table (mean AUC per arm and lr, 10 pilot seeds, tuning eval; no test, n = 10). "
                              "SC_CONCLUSIONS.md section 7 files the 10-seed sweeps under [E], an under-claim for "
                              "these four lrs",
                         f"{D_LR} Stage L0 and 'Allowed readings' ('The pilot selection table is reported in full "
                         f"... descriptive only'); {LR_PRE_REL}:selection; {LR_SEL}")
            return L("E", "X2 extension of the Hopper sweep (lr 2.5e-4), specified before its runs; not part of the "
                          "frozen selection grid", f"{D_X2}; {D_CONC} section 4.1")
        return L("PH", "per-arm final / det final / other endpoints of the Hopper sweep are not named in LR_DESIGN.md "
                       "or X2_DESIGN.md", f"{D_LR}; {D_X2}")
    if g == "lunar_sweep":
        if ep in ("undisc_auc", "final_return", "det_final_return"):
            return L("E", "X3b pre-specifies mean AUC +- SE and final / det final per arm and lr", f"{D_X3} X3b")
        return L("PH", "not a pre-specified X3b output", f"{D_X3} X3b")
    return dict(endpoint_label(cell, ep), why="arm means of: " + endpoint_label(cell, ep)["why"])


LABEL_NOTES = [
    "Stage 1 Z cells at c = 1 failed G1 and are exploratory [E] for every endpoint, although their secondaries were "
    "computed under the pre-registered CI-only plan (DESIGN.md section 4 G1; SC_CONCLUSIONS.md labels).",
    "X1 secondaries (final, det final, return at 50 %, discounted AUC, instability) are [PH]: X_DESIGN.md names only "
    "d(N+) on AUC (plus S, value EV, KL); the secondaries first appear in analyze_x1.py.",
    "X3b (Lunar sweep): the paired d of AUC is [E] (X3_DESIGN.md: 'mean paired d per lr with a t CI'); final and det "
    "final are pre-specified per ARM only, so their paired d is [PH]; instability is [PH] (SC_CONCLUSIONS.md 4.1).",
    "Hopper sweep: arm-mean AUC at the four lr-pilot lrs (5e-4, 1e-3, 2e-3, 4e-3) is [P]: it is the frozen, "
    "pre-registered DESCRIPTIVE lr pilot selection table of the lr follow-up (LR_DESIGN.md Stage L0 and 'Allowed "
    "readings'; configs/next_phase_lr/preregistration.json selection), n = 10 on the tuning eval, no test. "
    "SC_CONCLUSIONS.md section 7 files the 10-seed sweeps under [E], an under-claim for these four rows. The 2.5e-4 "
    "row is X2's extension and stays [E]. Arm-mean final / det final and every per-lr paired d are [PH].",
    "Best-lr marks (lr_tables.*.best_in_sweep): only the Hopper arm-mean AUC over the four lr-pilot lrs follows a "
    "pre-registered rule (LR_DESIGN.md Stage L0: highest mean; lrs with mean >= best - SE(best) are tied; the "
    "smallest tied lr is chosen) and is [P]; it reproduces configs/next_phase_lr/selection.json (SC-off 5e-4; "
    "SC-on best 2e-3, ties {1e-3, 2e-3}, chosen 1e-3). Every other best-lr mark (finals, the 5-lr grid with X2's "
    "2.5e-4, Lunar X3b, which has 'No test or decision rule') is [PH].",
    "T3 speed-versus-final rows carry one label per component: AUC as in T1 ([C] for confirmatory Stage 1 cells), "
    "return at 50 %, final and det final as their own endpoint labels ([D] for Stage 1 secondaries, [P] for the lr "
    "confirm, [E] for X3a, [PH] for X1 and the X3b/Hopper-sweep paired finals). The 'pattern' column (speed-only / "
    "trade-off / both improve, from the signs of several unadjusted CIs) is a classification introduced in this "
    "consolidation, in no design document, and is [PH] in every row.",
    "Practical contrasts that use a c = 1 Z cell (arm a) stay [D]: DESIGN.md section 5 names them before the runs "
    "and preregistration.json keeps them in families.practical (CI only), marking only arm a 'exploratory'; unlike "
    "F2, the practical family has no 'excluded' list. The table notes 'uses an exploratory (Z) cell' on these rows "
    "(SC_CONCLUSIONS.md: '[D; ... the Z rows use exploratory cells]'). The two F2 contrasts with a Z cell ARE "
    "excluded by preregistration.json families.F2.excluded and are listed as 'F2-excluded' [E].",
    "d(X3a, 5e-4) - d(Stage 1, 1e-3) (Welch) is [E], not [PH]: X3_DESIGN.md names it as X3a's key contrast. Likewise "
    "X3a's unpaired arm checks (vs lr-confirm SC-off, vs Stage 1 and lr-confirm SC-on) and X1's d(N+) - d(N) and "
    "N+ off - N on are [E]. The lr-confirm vs Stage 1 arm contrasts, X3a off vs Stage 1 off, and X1's N+ off - N off "
    "and N+ on - N on are [PH]. Non-AUC endpoints of every Welch contrast are [PH].",
    "Sign-flip p-values are reported for every paired endpoint as requested; they are inferential only for [C] "
    "(Holm) and the [P] primary; elsewhere they are descriptive.",
    "X4 (configs/next_phase_x4/X4_DESIGN.md, frozen with x4_manifest.json before its first run) is a pre-registered "
    "follow-up [P] with its own Holm family of 3 (H1, H2, H3; fixed size; a test with < 3 complete pairs enters as "
    "p = 1 and reads 'not evaluable'). H1-H3 AUC: [P] with the X4 Holm p. Their secondaries (final, det final, "
    "return at 10 % / 50 %, discounted AUC, instability): [P], CI only. S1 (Lunar on@4e-3 - off@2e-3): [P] "
    "pre-registered sensitivity, outside the family, unadjusted sign-flip p. The paired within-seed Lunar SC-off lr "
    "contrasts and the unpaired Welch contrasts listed in the design are [D] (pre-registered, CI only). X4 arm means "
    "are [P] descriptive. The 'usable step-size range' conditions and the 'grows with the step size' check use [D] "
    "contrasts, but their pass/fail thresholds ('worse' = CI below 0, 'not worse' = CI lower bound above -delta, "
    "'positive' = CI above 0) are not in X4_DESIGN.md: they are operationalised in this consolidation, so each such "
    "verdict and the wording it allows is labelled '[D] contrasts; verdict threshold [PH]' (verdict_label PH, with a "
    "caveat string and the verdict under alternative thresholds; see the X4 section).",
    "Interim X4 looks are descriptive only (X4_DESIGN.md 'Interim looks'): while any X4 run is not terminal, every "
    "X4 entry carries interim = true and its run counts, and control_tables.md opens with an INTERIM banner.",
]


# ------------------------------------------------------------------------------------------------------- analysis
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="results/consolidated")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--x4-results", default=X4_RESULTS,
                    help="X4 analysis JSON written by the frozen scripts/next_phase/analyze_x4.py, used for the X4 "
                         "cross-check when it exists (default: %(default)s)")
    ap.add_argument("--require-x4-complete", action="store_true",
                    help="fail (exit 3, nothing written) unless all 240 X4 runs are terminal and the X4 analysis "
                         "JSON exists, is not interim, covers the same runs and cross-checks with 0 mismatches")
    a = ap.parse_args()
    if a.workers > 8:
        raise SystemExit("at most 8 workers (shared machine)")
    t0 = time.time()
    out_dir = (ROOT / a.out) if not Path(a.out).is_absolute() else Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    pre, fresh = rd(PRE), rd(FRESH)
    an = pre["analysis"]
    FLIPS, FSEED, NBOOT, LEVEL = int(an["signflip"]["flips"]), int(an["signflip"]["seed"]), \
        int(an["bootstrap_resamples"]), float(an["ci_level"])
    eqv = pre["endpoints"]["equivalence"]

    # ---- constants
    const = {}
    for task in ("lunar", "hopper"):
        ref, fg = pre["reference"][task], fresh["tasks"][task]
        J, delta, ppo = float(ref["J_random"]), float(ref["delta"]), float(fg["median_ppo_auc"])
        G = ppo - J
        const[task] = {
            "J_random": J, "J_random_source": f"{D_PRE}:reference.{task}.J_random "
                                               f"(= configs/followup/fresh_gate.json:tasks.{task}.J_random)",
            "delta": delta, "delta_source": f"{D_PRE}:reference.{task}.delta; rule "
                                            f"configs/followup/fresh_gate.json:tasks.{task}.delta_rule = "
                                            f"'{fg['delta_rule']}'",
            "ppo_median_auc": ppo, "ppo_source": f"configs/followup/fresh_gate.json:tasks.{task}.median_ppo_auc "
                                                 "(median of the 3 fresh-gate PPO runs, seeds 100-102)",
            "ppo_auc_by_seed": fg["ppo_auc"], "A_ref": float(ref["A_ref"]),
            "A_ref_source": f"{D_PRE}:reference.{task}.A_ref",
            "G_task": G, "G_task_definition": "median fresh-PPO AUC - J_random (= 20 delta)",
            "G_minus_20delta": G - 20 * delta,
            "equivalence_margin": eqv[task]["equiv"], "large_effect_margin": eqv[task].get("large"),
            "margins_source": f"{D_PRE}:endpoints.equivalence.{task}",
        }
        assert abs(G - 20 * delta) < 1e-9 * G, (task, G, 20 * delta)
    const["inference"] = {"signflip_flips": FLIPS, "signflip_seed": FSEED, "bootstrap_resamples": NBOOT,
                          "bootstrap_seed": 0, "ci_level": LEVEL,
                          "source": f"{D_PRE}:analysis; sc_rl.next_phase.stats.summarize / sign_flip_mc / bootstrap_ci",
                          "exact_sign_flip": "sign_flip_exact_p added for n <= 20 (sc_rl.next_phase.stats.sign_flip_exact)"}
    const["unstable_definition"] = UNSTABLE_DEF
    code = {}
    for rel, key in (("src/sc_rl/analysis.py", "analysis.py"), ("src/sc_rl/followup/analysis.py", "followup/analysis.py"),
                     ("src/sc_rl/next_phase/stats.py", "next_phase/stats.py")):
        h = sha256(ROOT / rel)
        code[rel] = {"sha256": h, "frozen_sha256": pre["analysis_code"].get(key),
                     "matches_frozen": h == pre["analysis_code"].get(key)}
    const["analysis_code"] = code

    cells = stage1_cells(pre) + other_cells()
    xcells = x4_cells()

    # ---- load every run (pool)
    paths = {}
    for c in cells:
        for arm in ("off", "on"):
            for s in c["seeds"]:
                paths[c[arm].format(s=s)] = const[c["task"]]["J_random"]
    old_paths = set(paths)
    for arm, (task, *_r, pat) in X4_ARMS.items():
        for s in X4_SEEDS:
            paths[pat.format(s=s)] = const[task]["J_random"]
    jobs = sorted(paths.items())
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        runs = {r["path"]: r for r in ex.map(load_run, jobs, chunksize=16)}
    t_load = time.time() - t0
    print(f"loaded {len(runs)} run dirs in {t_load:.0f}s", flush=True)

    # ---- X4 status (terminal or not) -> interim flag for every X4 entry
    x4_status = {"planned": 0, "complete": 0, "failed_terminal": 0, "pending": 0, "by_arm": {}}
    for arm, (*_r, pat) in X4_ARMS.items():
        st = [runs[pat.format(s=s)]["status"] for s in X4_SEEDS]
        b = {"planned": len(st), "complete": sum(s == "complete" for s in st),
             "failed_terminal": sum(s in TERMINAL_FAIL for s in st)}
        b["pending"] = b["planned"] - b["complete"] - b["failed_terminal"]
        x4_status["by_arm"][arm] = b
        for k in ("planned", "complete", "failed_terminal", "pending"):
            x4_status[k] += b[k]
    x4_interim = x4_status["pending"] > 0
    x4_status["interim"] = x4_interim
    if x4_interim:
        print(f"*** X4 INTERIM: {x4_status['complete']} complete, {x4_status['failed_terminal']} failed, "
              f"{x4_status['pending']} not terminal of {x4_status['planned']} ***", flush=True)
        if a.require_x4_complete:
            fail(f"--require-x4-complete: {x4_status['pending']} X4 runs are not terminal "
                 f"({ {k: v['pending'] for k, v in x4_status['by_arm'].items() if v['pending']} }); nothing written")

    # ---- audit: training-code hash for every run, config hash where a frozen manifest row exists
    frozen_cfg = {}
    for f in (NP_MAN, LR_MAN, X1_MAN, X3_MAN):
        for r in json.load(open(f))["runs"]:
            frozen_cfg[r["run_id"]] = r["config_hash"]
    for rid, h in rd(LR_PRE).get("pilot_run_config_hashes", {}).items():
        frozen_cfg.setdefault(rid, h)
    code_hash = pre["code_hash"]
    invalid, audit = set(), {"frozen_code_hash": code_hash, "checked": 0, "code_hash_mismatch": [],
                             "config_hash_checked": 0, "config_hash_mismatch": []}
    for p, r in runs.items():
        if p not in old_paths:          # X4 runs: audited below against the X4 frozen manifest
            continue
        if not r["exists"] or r.get("code_hash") is None:
            continue
        audit["checked"] += 1
        if r["code_hash"] != code_hash:
            audit["code_hash_mismatch"].append(r["run_id"])
            invalid.add(p)
        if r["run_id"] in frozen_cfg:
            audit["config_hash_checked"] += 1
            if frozen_cfg[r["run_id"]] != r["config_hash"]:
                audit["config_hash_mismatch"].append(r["run_id"])
                invalid.add(p)
    audit["note"] = ("config hashes are checked against configs/next_phase/run_manifest.json, "
                     "configs/next_phase_lr/run_manifest.json (+ preregistration pilot_run_config_hashes), "
                     "x1_manifest.json and x3_manifest.json; X2 and X3b runs have no frozen config row "
                     "(code hash checked only)")
    audit["x4"] = x4_audit(runs, invalid)

    def vals(c: dict, arm: str, key: str) -> dict:
        """{seed: value} for every planned seed (NaN unless complete and audit-valid)."""
        out = {}
        for s in c["seeds"]:
            p = c[arm].format(s=s)
            r = runs[p]
            ok = r["status"] == "complete" and p not in invalid
            if key == "unstable":
                out[s] = float(r["unstable"]) if ok and r["unstable"] is not None else float("nan")
            else:
                out[s] = r[key] if ok else float("nan")
        return out

    # ---- per-cell bookkeeping and jobs
    sjobs = []
    meta = {}
    for c in cells + xcells:
        task = c["task"]
        is_x4 = c["group"] == "x4"
        info = {"arms": {}}
        for arm in ("off", "on"):
            rs = [runs[c[arm].format(s=s)] for s in c["seeds"]]
            states = [r["status"] for r in rs]
            ps = [c[arm].format(s=s) for s in c["seeds"]]
            # X4 runs may not have started: provenance only from runs that already wrote their manifest
            have = [r for r in rs if r["exists"] and (not is_x4 or r.get("code_hash") is not None)]
            lrs = sorted({r.get("actor_lr") for r in have}, key=lambda x: (x is None, x))
            fe = sorted({(r.get("final_episodes"), r.get("det_final_episodes"), r.get("eval_episodes"))
                         for r in have}, key=str)
            info["arms"][arm] = {
                "planned": len(rs), "complete_valid": sum(s == "complete" and p not in invalid
                                                          for s, p in zip(states, ps)),
                "failed_terminal": {r["run_id"]: r["status"] for r in rs if r["status"] in TERMINAL_FAIL},
                "unfinished_or_missing": [r["run_id"] for r in rs if r["status"] not in TERMINAL_FAIL + ("complete",)],
                "audit_invalid": [Path(p).name for p in ps if p in invalid],
                "actor_lr_recorded": lrs, "eval_protocol": fe,
                "methods_recorded": sorted({r.get("method") for r in rs if r["exists"]}, key=str),
                "aux_k_recorded": sorted({r.get("aux_k") for r in rs if r["exists"]}, key=str),
                "action": sorted({r.get("action") for r in rs if r["exists"]}, key=str),
            }
            if is_x4 and not have:      # X4 arm not started yet: nothing recorded to check
                continue
            assert len(lrs) == 1 and abs(lrs[0] - c["lr_planned"][arm]) < 1e-12, (c["id"], arm, lrs)
            assert len(fe) == 1, (c["id"], arm, fe)
        if is_x4:
            fes = [info["arms"][arm]["eval_protocol"] for arm in ("off", "on") if info["arms"][arm]["eval_protocol"]]
            info["eval_set"] = {100: "confirm", 20: "tuning"}[fes[0][0][0]] if fes else "confirm"
            assert all(f == fes[0] for f in fes) and info["eval_set"] == "confirm", (c["id"], fes)
        else:
            info["eval_set"] = {100: "confirm", 20: "tuning"}[info["arms"]["off"]["eval_protocol"][0][0]]
            assert info["arms"]["on"]["eval_protocol"] == info["arms"]["off"]["eval_protocol"]
        info["values"] = {}
        n_auc = len(ST.paired(vals(c, "on", "undisc_auc"), vals(c, "off", "undisc_auc"))["seeds"])
        info["evaluable"] = (not is_x4) or n_auc >= 3      # X4_DESIGN.md: < 3 complete pairs -> not evaluable
        for key in ENDPOINTS + EXTRA + ("unstable",):
            on, off = vals(c, "on", key), vals(c, "off", key)
            pr = ST.paired(on, off)
            info["values"][key] = {"on": on, "off": off, "paired": pr}
            if (key in EXTRA and not is_x4) or not info["evaluable"]:
                continue
            kw = {"flips": FLIPS, "seed": FSEED, "n_boot": NBOOT, "level": LEVEL}
            if key == "undisc_auc":
                m = eqv.get(task, {})
                kw.update(delta=const[task]["delta"], equiv=m.get("equiv"), large=m.get("large"))
            sjobs.append(((c["id"], key), [pr["d"][s] for s in pr["seeds"]], kw))
        meta[c["id"]] = info

    # ---- contrasts (F2 interactions, practical, Welch, paired sweep contrast)
    by_s1 = {c["stage1_cell"]: c for c in cells if c["group"] == "stage1"}
    fam = pre["families"]
    f2 = []
    for e, conf in [(e, True) for e in fam["F2"]["members"]] + [(e, False) for e in fam["F2"].get("excluded", [])]:
        keep = set(e["seeds"])
        da = {s: x for s, x in meta[f"np.{e['a']}"]["values"]["undisc_auc"]["paired"]["d"].items() if s in keep}
        db = {s: x for s, x in meta[f"np.{e['b']}"]["values"]["undisc_auc"]["paired"]["d"].items() if s in keep}
        it = ST.interaction(da, db)
        key = f"d({e['a']}) - d({e['b']})"
        kw = {"flips": FLIPS if conf else 0, "seed": FSEED, "n_boot": NBOOT, "level": LEVEL,
              "delta": const[e["task"]]["delta"]}
        sjobs.append((("F2", key), [it["d"][s] for s in it["seeds"]], kw))
        f2.append({"id": key, "task": e["task"], "a": e["a"], "b": e["b"], "confirmatory": conf,
                   "n_shared_seeds": len(keep), "missing": it["missing_or_failed"],
                   "excluded_because": e.get("excluded_because")})
    prac = []
    for p in fam["practical"]:
        A, B = p["a"], p["b"]
        va = meta[f"np.{A['cell']}"]["values"]["undisc_auc"][A["arm"]]
        vb = meta[f"np.{B['cell']}"]["values"]["undisc_auc"][B["arm"]]
        pr = ST.paired(va, vb)
        key = f"{A['cell']}[{A['arm']}] - {B['cell']}[{B['arm']}]"
        sjobs.append((("practical", key), [pr["d"][s] for s in pr["seeds"]],
                      {"flips": 0, "seed": FSEED, "n_boot": NBOOT, "level": LEVEL, "delta": const[p["task"]]["delta"]}))
        prac.append({"id": key, "task": p["task"], "a": A, "b": B, "missing_or_failed": pr["missing_or_failed"],
                     "uses_exploratory_cell": "exploratory" in (A["label"], B["label"])})
    # paired SC-off 5e-4 vs SC-off 1e-3 on the Hopper pilot seeds (hopper_lr_paired.json) [PH]
    hs = {c["lr_planned"]["off"]: c for c in cells if c["group"] == "hopper_sweep"}
    sweep_pairs = {}
    for key in ("undisc_auc", "final_return", "det_final_return"):
        pr = ST.paired(meta[hs[5e-4]["id"]]["values"][key]["off"], meta[hs[1e-3]["id"]]["values"][key]["off"])
        sjobs.append((("sweep_off", key), [pr["d"][s] for s in pr["seeds"]],
                      {"flips": FLIPS, "seed": FSEED, "n_boot": NBOOT, "level": LEVEL}))
        sweep_pairs[key] = pr

    # X4 per-arm values ({seed: value}, NaN unless complete and audit-valid) and the paired within-seed Lunar
    # SC-off lr contrasts [D] (CI only, flips 0 and delta = Lunar delta, as analyze_x4.paired_endpoint)
    def pvals(pat: str, seeds, key: str) -> dict:
        out = {}
        for s in seeds:
            p = pat.format(s=s)
            r = runs[p]
            ok = r["status"] == "complete" and p not in invalid
            if key == "unstable":
                out[s] = float(r["unstable"]) if ok and r["unstable"] is not None else float("nan")
            else:
                out[s] = r[key] if ok else float("nan")
        return out

    x4v = {arm: {key: pvals(v[6], X4_SEEDS, key) for key in X4_ENDPOINTS + ("unstable",)}
           for arm, v in X4_ARMS.items()}
    x4_within_pairs = {}
    for name, ka, kb in X4_WITHIN:
        for key in X4_WITHIN_KEYS:
            pr = ST.paired(x4v[ka][key], x4v[kb][key])
            x4_within_pairs[(name, key)] = pr
            if len(pr["seeds"]) >= 3:
                sjobs.append((("x4_within", name, key), [pr["d"][s] for s in pr["seeds"]],
                              {"flips": 0, "seed": FSEED, "n_boot": NBOOT, "level": LEVEL,
                               "delta": const["lunar"]["delta"]}))

    # run all summaries in the pool
    print(f"computing {len(sjobs)} paired summaries ...", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        S = dict(ex.map(summ_job, sjobs, chunksize=1))
    t_stats = time.time() - t0 - t_load
    print(f"summaries done in {t_stats:.0f}s", flush=True)

    # ---- assemble cells
    out_cells = []
    x4_not_evaluable = []
    for c in cells + xcells:
        task, info = c["task"], meta[c["id"]]
        is_x4 = c["group"] == "x4"
        if not info["evaluable"]:
            x4_not_evaluable.append({"id": c["id"], "x4_test": c["x4_test"],
                                     "n_pairs": len(info["values"]["undisc_auc"]["paired"]["seeds"]),
                                     "reason": "fewer than 3 complete pairs (X4_DESIGN.md: not evaluable; a "
                                               "family member enters Holm with p = 1)"})
            continue
        J, G = const[task]["J_random"], const[task]["G_task"]
        ent = {"id": c["id"], "group": c["group"], "task": task, "algo": c["algo"], "lag": c["lag"], "cap": c["cap"],
               "critic": c["critic"], "critic_run_token": c["critic_run_token"],
               "lr": {"off": c["lr_planned"]["off"], "on": c["lr_planned"]["on"]},
               "aux_K": {"value": c["K"], "note": "exact action sum (discrete actions); config aux_k unused"
                         if task == "lunar" else "Gaussian centre: analytic term + K-sample residual",
                         "recorded_config_aux_k": info["arms"]["off"]["aux_k_recorded"]},
               "seeds": {"first": min(c["seeds"]), "last": max(c["seeds"]), "n_planned": len(c["seeds"])},
               "eval_set": info["eval_set"],
               "eval_protocol": dict(zip(("final_episodes", "det_final_episodes", "interval_episodes"),
                                         info["arms"]["off"]["eval_protocol"][0])),
               "source_glob": {arm: c[arm].replace("{s}", "*") for arm in ("off", "on")},
               "source_experiment": c.get("source_experiment", {"stage1": "NP Stage 1", "lr_confirm":
                                          "lr follow-up Stage L1", "x1": "X1", "x3a": "X3a"}.get(c["group"])),
               "arm_counts": {arm: {k: v for k, v in info["arms"][arm].items()
                                    if k not in ("eval_protocol", "aux_k_recorded")} for arm in ("off", "on")},
               "n_pairs": len(info["values"]["undisc_auc"]["paired"]["seeds"]),
               "pairs_missing_or_failed": info["values"]["undisc_auc"]["paired"]["missing_or_failed"]}
        lab = endpoint_label(c, "undisc_auc")
        ent["label"] = lab["label"]
        ent["label_basis"] = lab
        if c["group"] == "stage1":
            ent["stage1"] = {"cell": c["stage1_cell"], "prereg_label": c["stage1_label"], "family": c["family"],
                             "reasons": c["reasons"], "layer": c["layer"]}
        eps = {}
        for key in (X4_ENDPOINTS if is_x4 else ENDPOINTS):
            sm = S[(c["id"], key)]
            pr = info["values"][key]["paired"]
            ru = key in RETURN_UNIT or (is_x4 and key == "return_at_10pct")
            e = {"label": endpoint_label(c, key)["label"], "label_basis": endpoint_label(c, key),
                 "arm_label": arm_label(c, key)["label"], "arm_label_basis": arm_label(c, key),
                 "unit": "undiscounted return" if ru else "discounted return (raw only)",
                 "paired": sm, "n_pairs": len(pr["seeds"]), "missing_or_failed": pr["missing_or_failed"],
                 "arms": {}}
            for arm in ("off", "on"):
                v = np.array([info["values"][key][arm][s] for s in pr["seeds"]], float)
                arm_e = {"n": int(len(v)), "mean": float(v.mean()) if len(v) else float("nan"),
                         "sd": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
                         "se": float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")}
                if ru:
                    arm_e["norm_score"] = score(arm_e["mean"], J, G)
                    arm_e["norm_score_se"] = 100 * arm_e["se"] / G
                e["arms"][arm] = arm_e
            if ru:
                e["pct"] = {"mean": pct(sm["mean"], G), "t_ci": [pct(x, G) for x in sm["t_ci"]],
                            "bootstrap_ci": [pct(x, G) for x in sm["bootstrap_ci"]], "sd": pct(sm["sd"], G)}
            e["ci_direction"] = direction(sm.get("t_ci"))
            eps[key] = e
        ent["endpoints"] = eps
        # instability
        uv = info["values"]["unstable"]
        rates = {}
        for arm in ("off", "on"):
            x = [v for v in uv[arm].values() if math.isfinite(v)]
            rates[arm] = {"n": len(x), "n_unstable": int(sum(x)), "rate": float(np.mean(x)) if x else float("nan")}
        ul = endpoint_label(c, "unstable")
        ent["instability"] = {"label": ul["label"], "label_basis": ul, "definition": UNSTABLE_DEF,
                              "rate": rates, "paired_diff": S[(c["id"], "unstable")],
                              "note": "rate over every complete, audit-valid run of the arm with a defined indicator "
                                      "(as analyze.py); paired diff = on - off indicator on complete pairs"}
        if is_x4:
            ent["interim"] = x4_interim
            ent["x4_status"] = {k: x4_status["by_arm"][c["x4_arms"][k]] for k in ("off", "on")}
            ent["x4"] = {"test": c["x4_test"], "role": c["x4_role"], "description": c["x4_description"],
                         "arms": c["x4_arms"], "design": D_X4,
                         "sensitivity_worst_rank": worst_rank_x4(runs, invalid, c, info),
                         "note": "complete pairs only; failures per arm in arm_counts; worst-rank sensitivity "
                                 "(sc_rl.next_phase.stats.worst_rank_test(on, off), failed run = worst value) as "
                                 "analyze_x4.worst_rank"}
        out_cells.append(ent)
    cmap = {c["id"]: c for c in out_cells}

    # Holm (frozen family sizes; a member without an evaluable test enters as p = 1)
    st1 = rd(STORED["stage1"])
    holm_out = {}
    for fname in ("F1", "F3"):
        mem = list(fam[fname]["members"])
        ps = {m: num(S[(f"np.{m}", "undisc_auc")].get("sign_flip", {}).get("p")) for m in mem}
        adj = ST.holm({m: p if math.isfinite(p) else 1.0 for m, p in ps.items()})
        holm_out[fname] = {"members": mem, "holm_size": len(mem), "holm_size_frozen": fam[fname].get("holm_size"),
                           "endpoint": "undisc_auc (paired d = SC-on - SC-off)", "label": "C",
                           "source": f"{D_NP} section 5; {D_PRE} families.{fname}; {STORED['stage1']}:{fname}"}
        for m in mem:
            stored = st1[fname]["tests"][m]
            cmap[f"np.{m}"]["holm"] = {"family": fname, "holm_size": len(mem), "p_mc": ps[m], "p_holm": adj[m],
                                       "stored_p_holm": stored["p_holm"],
                                       "verified": abs(adj[m] - stored["p_holm"]) <= TOL,
                                       "significant": adj[m] < 1 - LEVEL,
                                       "source": f"{STORED['stage1']}:{fname}.tests[{m}]"}

    # ---- contrasts
    contrasts = []
    f2_ps = {e["id"]: num(S[("F2", e["id"])].get("sign_flip", {}).get("p")) for e in f2 if e["confirmatory"]}
    f2_adj = ST.holm({k: p if math.isfinite(p) else 1.0 for k, p in f2_ps.items()})
    holm_out["F2"] = {"members": [e["id"] for e in f2 if e["confirmatory"]], "holm_size": len(f2_ps),
                      "holm_size_frozen": fam["F2"].get("holm_size"),
                      "endpoint": "undisc_auc interaction: per-seed d(a) - d(b) on the shared seeds", "label": "C",
                      "excluded": [{"id": e["id"], "excluded_because": e["excluded_because"], "label": "E"}
                                   for e in f2 if not e["confirmatory"]],
                      "source": f"{D_NP} section 5 F2; {D_PRE} families.F2; {STORED['stage1']}:F2"}
    assert holm_out["F2"]["holm_size"] == len(fam["F2"]["members"]) == 4
    for e in f2:
        sm = S[("F2", e["id"])]
        G = const[e["task"]]["G_task"]
        lab = (L("C", "pre-registered F2 interaction (Holm over 4 confirmatory members)", f"{D_NP} section 5 F2; {D_PRE} families.F2")
               if e["confirmatory"] else
               L("E", f"F2 contrast excluded from the family ({e['excluded_because']}); CI only",
                 f"{D_PRE} families.F2.excluded"))
        ent = {"id": f"{'F2' if e['confirmatory'] else 'F2-excluded'}: {e['id']}",
               "kind": "F2_interaction" if e["confirmatory"] else "F2_excluded_interaction", "task": e["task"],
               "type": "paired per-seed d(a) - d(b)",
               "label": lab["label"], "label_basis": lab, "endpoint": "undisc_auc", "n": sm["n"],
               "d": sm["mean"], "ci": sm["t_ci"], "bootstrap_ci": sm["bootstrap_ci"], "sd": sm["sd"],
               "d_pct": pct(sm["mean"], G), "ci_pct": [pct(x, G) for x in sm["t_ci"]], "summary": sm,
               "missing": e["missing"]}
        if e["confirmatory"]:
            stored = st1["F2"]["tests"][e["id"]]
            ent["holm"] = {"family": "F2", "holm_size": len(f2_ps), "p_mc": f2_ps[e["id"]], "p_holm": f2_adj[e["id"]],
                           "stored_p_holm": stored["p_holm"], "verified": abs(f2_adj[e["id"]] - stored["p_holm"]) <= TOL}
        contrasts.append(ent)
    for p in prac:
        sm = S[("practical", p["id"])]
        G = const[p["task"]]["G_task"]
        lab = L("D", "pre-registered practical contrast, CI only" + ("; uses an exploratory (Z) cell"
                                                                    if p["uses_exploratory_cell"] else ""),
                f"{D_NP} section 5 'Practical contrasts'; {D_PRE} families.practical")
        contrasts.append({"id": f"practical: {p['id']}", "kind": "practical", "task": p["task"],
                          "type": "paired arm a - arm b on shared seeds", "label": lab["label"], "label_basis": lab,
                          "endpoint": "undisc_auc", "n": sm["n"], "d": sm["mean"], "ci": sm["t_ci"],
                          "bootstrap_ci": sm["bootstrap_ci"], "sd": sm["sd"], "d_pct": pct(sm["mean"], G),
                          "ci_pct": [pct(x, G) for x in sm["t_ci"]], "summary": sm,
                          "missing": p["missing_or_failed"], "uses_exploratory_cell": p["uses_exploratory_cell"],
                          "note": ("uses an exploratory (Z) cell: arm a "
                                   f"{p['a']['cell']} failed G1 (preregistration.json families.practical marks "
                                   "it 'exploratory'); the contrast itself is pre-registered, CI only"
                                   if p["uses_exploratory_cell"] else "")})

    def arm_vals(cid, arm, key):
        v = meta[cid]["values"][key]
        seeds = v["paired"]["seeds"]
        return [v[arm][s] for s in seeds]

    def d_vals(cid, key):
        v = meta[cid]["values"][key]["paired"]
        return [v["d"][s] for s in v["seeds"]]

    s1N, lrc, x1, x3 = "np.hopper.tis_gae.L4.c1.N", "lr.hopper.tis_gae.L4.c1.N.off5e-4.on1e-3", \
        "x1.hopper.tis_gae.L4.c1.Nplus", "x3a.hopper.tis_gae.L4.c1.N.lr5e-4"
    WEL = [
        # id, a(), b(), AUC label, why, source, stored keys
        ("lr-confirm SC-off(5e-4) - Stage 1 SC-off(1e-3)", lambda k: arm_vals(lrc, "off", k),
         lambda k: arm_vals(s1N, "off", k), "PH", "unpaired lr-confirm vs Stage 1 arm contrast, chosen after the lr "
         "confirm result", f"{D_CONC} sections 3.2, 7 ('unpaired lr-confirm against Stage 1 contrasts')",
         ("x3", "lroff5e-4_minus_s1off1e-3")),
        ("lr-confirm SC-on(1e-3) - Stage 1 SC-on(1e-3)", lambda k: arm_vals(lrc, "on", k),
         lambda k: arm_vals(s1N, "on", k), "PH", "unpaired replication check of SC-on at 1e-3 across seed sets, "
         "chosen after the results", f"{D_CONC} sections 3.2, 7", ("x3", "lron1e-3_minus_s1on1e-3")),
        ("d(X3a, 5e-4) - d(Stage 1, 1e-3)", lambda k: d_vals(x3, k), lambda k: d_vals(s1N, k), "E",
         "X3_DESIGN.md names this Welch contrast as X3a's key contrast (AUC), before the runs", f"{D_X3} X3a "
         "'Key contrast'", ("x3", "d_x3_minus_d_stage1")),
        ("X3a SC-off(5e-4) - lr-confirm SC-off(5e-4)", lambda k: arm_vals(x3, "off", k),
         lambda k: arm_vals(lrc, "off", k), "E", "pre-specified unpaired arm check (replication across seed sets)",
         f"{D_X3} X3a 'Unpaired arm checks'", ("x3", "x3off_minus_lroff (both 5e-4, replication)")),
        ("X3a SC-on(5e-4) - Stage 1 SC-on(1e-3)", lambda k: arm_vals(x3, "on", k), lambda k: arm_vals(s1N, "on", k),
         "E", "pre-specified unpaired arm check", f"{D_X3} X3a 'Unpaired arm checks'", ("x3", "x3on5e-4_minus_s1on1e-3")),
        ("X3a SC-on(5e-4) - lr-confirm SC-on(1e-3)", lambda k: arm_vals(x3, "on", k),
         lambda k: arm_vals(lrc, "on", k), "E", "pre-specified unpaired arm check", f"{D_X3} X3a 'Unpaired arm checks'",
         ("x3", "x3on5e-4_minus_lron1e-3")),
        ("X3a SC-off(5e-4) - Stage 1 SC-off(1e-3)", lambda k: arm_vals(x3, "off", k),
         lambda k: arm_vals(s1N, "off", k), "PH", "not among X3a's listed arm checks (added in analyze_x3.py)",
         f"{D_X3} X3a; scripts/next_phase/analyze_x3.py", ("x3", "x3off5e-4_minus_s1off1e-3")),
        ("d(X1, N+) - d(Stage 1, N)", lambda k: d_vals(x1, k), lambda k: d_vals(s1N, k), "E",
         "X_DESIGN.md key comparison (Welch), before the X1 runs", f"{D_X1} Stage X1 'Key comparison'",
         ("x1", "d_Nplus_minus_d_N")),
        ("X1 N+ SC-off - Stage 1 N SC-on", lambda k: arm_vals(x1, "off", k), lambda k: arm_vals(s1N, "on", k), "E",
         "X_DESIGN.md practical contrast (Welch), before the X1 runs", f"{D_X1} Stage X1 'Practical contrast'",
         ("x1", "Nplus_off_minus_N_on")),
        ("X1 N+ SC-off - Stage 1 N SC-off", lambda k: arm_vals(x1, "off", k), lambda k: arm_vals(s1N, "off", k), "PH",
         "not in X_DESIGN.md (added in analyze_x1.py)", f"{D_X1}; scripts/next_phase/analyze_x1.py",
         ("x1", "Nplus_off_minus_N_off")),
        ("X1 N+ SC-on - Stage 1 N SC-on", lambda k: arm_vals(x1, "on", k), lambda k: arm_vals(s1N, "on", k), "PH",
         "not in X_DESIGN.md (added in analyze_x1.py)", f"{D_X1}; scripts/next_phase/analyze_x1.py",
         ("x1", "Nplus_on_minus_N_on")),
    ]
    G_h = const["hopper"]["G_task"]
    welch_res = {}
    for name, fa, fb, lab_auc, why, src, stored_key in WEL:
        per = {}
        for key in ENDPOINTS + ("unstable",):
            if stored_key[0] == "x1" and key == "unstable":
                continue
            w = welch(fa(key), fb(key))
            if key == "undisc_auc":
                lab = L(lab_auc, why, src)
            else:
                lab = L("PH", f"{why}; endpoint other than AUC not named in the design", src)
            e = {"label": lab["label"], "label_basis": lab, **w}
            if key in RETURN_UNIT:
                e["d_pct"], e["ci_pct"] = pct(w["diff"], G_h), [pct(x, G_h) for x in w["ci"]]
            per[key] = e
        welch_res[name] = per
        a0 = per["undisc_auc"]
        contrasts.append({"id": f"welch: {name}", "kind": "welch_unpaired", "task": "hopper",
                          "type": "unpaired Welch 95 % CI across seed sets", "label": a0["label"],
                          "label_basis": a0["label_basis"], "endpoint": "undisc_auc (others under 'endpoints')",
                          "n": [a0["n_a"], a0["n_b"]], "d": a0["diff"], "ci": a0["ci"], "d_pct": a0["d_pct"],
                          "ci_pct": a0["ci_pct"], "endpoints": per, "stored_as": f"{STORED[stored_key[0]]}:"
                          f"{'x3a.endpoints.<ep>.' if stored_key[0] == 'x3' else 'endpoints.<ep>.'}{stored_key[1]}"})
    for key in ("undisc_auc", "final_return", "det_final_return"):
        sm = S[("sweep_off", key)]
        lab = L("PH", "paired SC-off 5e-4 vs 1e-3 on the pilot seeds, added after review", D_HLP)
        contrasts.append({"id": f"paired: Hopper sweep SC-off(5e-4) - SC-off(1e-3), pilot seeds [{key}]",
                          "kind": "paired_sweep", "task": "hopper", "type": "paired by pilot seed (tuning eval)",
                          "label": lab["label"], "label_basis": lab, "endpoint": key, "n": sm["n"], "d": sm["mean"],
                          "ci": sm["t_ci"], "bootstrap_ci": sm["bootstrap_ci"], "d_pct": pct(sm["mean"], G_h),
                          "ci_pct": [pct(x, G_h) for x in sm["t_ci"]], "summary": sm})

    # ---- X4: Holm family (fixed size 3), sensitivity S1, descriptive contrasts [D], per-arm entries [P]
    x4c = {c["x4"]["test"]: c for c in out_cells if c["group"] == "x4"}
    x4_raw = {t: (num(x4c[t]["endpoints"]["undisc_auc"]["paired"].get("sign_flip", {}).get("p")) if t in x4c
                  else float("nan")) for t in X4_FAMILY}
    x4_adj = holm_fixed(x4_raw)
    for t in X4_FAMILY:
        if t in x4c:
            c = x4c[t]
            c["holm"] = {"family": "X4", "holm_size": len(X4_FAMILY), "p_mc": x4_raw[t], "p_holm": x4_adj[t],
                         "significant": x4_adj[t] < X4_ALPHA,
                         "rule": "Holm over the fixed X4 family {H1, H2, H3}; a member with < 3 complete pairs "
                                 "enters as p = 1 (analyze_x4.holm_fixed)",
                         "source": f"{D_X4} 'Family X4'; {X4_ANALYSIS}"}
            c["x4"]["reading"] = x4_reading(c["endpoints"]["undisc_auc"]["paired"], x4_adj[t],
                                            const[c["task"]]["delta"])
    if "S1" in x4c:
        x4c["S1"]["x4"]["p_unadjusted"] = num(x4c["S1"]["endpoints"]["undisc_auc"]["paired"]
                                              .get("sign_flip", {}).get("p"))
    x4_counts_note = {"interim": x4_interim, "complete": x4_status["complete"],
                      "failed_terminal": x4_status["failed_terminal"], "pending": x4_status["pending"],
                      "planned": x4_status["planned"]}
    # paired within-seed Lunar SC-off lr contrasts [D]
    G_l = const["lunar"]["G_task"]
    lab_within = L("D", "pre-registered descriptive X4 contrast (CI only): paired within X4 seeds, Lunar SC-off at "
                        "two lrs", f"{D_X4} 'Descriptive (CI only)' (paired within X4 seeds); {X4_ANALYSIS} WITHIN")
    x4_contr = []
    for name, ka, kb in X4_WITHIN:
        eps = {}
        for key in X4_WITHIN_KEYS:
            if ("x4_within", name, key) not in S:
                continue
            sm = S[("x4_within", name, key)]
            e = {"label": "D", "label_basis": lab_within, "n": sm["n"], "d": sm["mean"], "ci": sm["t_ci"],
                 "bootstrap_ci": sm["bootstrap_ci"], "summary": sm,
                 "seeds": x4_within_pairs[(name, key)]["seeds"]}
            if key in RETURN_UNIT:
                e["d_pct"], e["ci_pct"] = pct(sm["mean"], G_l), [pct(x, G_l) for x in sm["t_ci"]]
            eps[key] = e
        disp = f"X4 within-seed: Lunar SC-off({lr_tag(X4_ARMS[ka][3])}) - SC-off({lr_tag(X4_ARMS[kb][3])})"
        if "undisc_auc" not in eps:
            x4_not_evaluable.append({"id": disp, "reason": "fewer than 3 complete pairs"})
            continue
        a0 = eps["undisc_auc"]
        x4_contr.append({"id": disp, "kind": "x4_within_seed", "task": "lunar", "x4_name": name,
                         "arms": {"a": ka, "b": kb}, "type": "paired by X4 seed (confirm eval)", "label": "D",
                         "label_basis": lab_within, "endpoint": "undisc_auc (others under 'endpoints')",
                         "n": a0["n"], "d": a0["d"], "ci": a0["ci"], "bootstrap_ci": a0["bootstrap_ci"],
                         "sd": a0["summary"]["sd"], "d_pct": a0["d_pct"], "ci_pct": a0["ci_pct"],
                         "summary": a0["summary"], "endpoints": eps, "interim": x4_interim,
                         "x4_status": x4_counts_note})

    # unpaired Welch contrasts across seed sets [D] (X4_DESIGN.md 'Descriptive'; analyze_x4.py descriptive_unpaired)
    def arm_all(cid, arm, key):     # every complete, audit-valid run of a cell's arm (analyze_x4 vals())
        return [v for v in meta[cid]["values"][key][arm].values() if math.isfinite(v)]

    def x4_all(arm, key):
        return [v for v in x4v[arm][key].values() if math.isfinite(v)]

    def dpair(a, b):
        pr = ST.paired(a, b)
        return [pr["d"][s] for s in pr["seeds"]]

    s1L, ls4, ls1, hs2 = ("np.lunar.tis_gae.L16.c1.N", "lsweep.lunar.tis_gae.L16.c1.N.lr4e-3",
                          "lsweep.lunar.tis_gae.L16.c1.N.lr1e-3", hs[2e-3]["id"])

    def mv(cid, arm, key):
        return meta[cid]["values"][key][arm]

    X4W = [  # (analyze_x4 name, display id, task, a(key), b(key))
        ("x4_lunar_off1e-3_minus_stage1_lunar_c1N_off1e-3 (replication)",
         "X4 Lunar SC-off(1e-3) - Stage 1 Lunar c1 N SC-off(1e-3) (replication)", "lunar",
         lambda k: x4_all("L-off-1e-3", k), lambda k: arm_all(s1L, "off", k)),
        ("x4_lunar_on4e-3_minus_stage1_lunar_c1N_on1e-3",
         "X4 Lunar SC-on(4e-3) - Stage 1 Lunar c1 N SC-on(1e-3)", "lunar",
         lambda k: x4_all("L-on-4e-3", k), lambda k: arm_all(s1L, "on", k)),
        ("d_H2_minus_d_stage1_lunar_c1N (lr x SC)", "d(X4 H2, Lunar 4e-3) - d(Stage 1 Lunar c1 N, 1e-3) (lr x SC)",
         "lunar", lambda k: dpair(x4v["L-on-4e-3"][k], x4v["L-off-4e-3"][k]), lambda k: d_vals(s1L, k)),
        ("d_H3_minus_d_stage1_hopper_c1N (lr x SC)",
         "d(X4 H3, Hopper 2e-3) - d(Stage 1 Hopper c1 N, 1e-3) (lr x SC)", "hopper",
         lambda k: dpair(x4v["H-on-2e-3"][k], x4v["H-off-2e-3"][k]), lambda k: d_vals(s1N, k)),
        ("d_H1_minus_pilot_d_on4e-3_off1e-3 (shrinkage)",
         "d(X4 H1) - pilot d(on 4e-3 - off 1e-3), X3b seeds 0-9 (shrinkage)", "lunar",
         lambda k: dpair(x4v["L-on-4e-3"][k], x4v["L-off-1e-3"][k]),
         lambda k: dpair(mv(ls4, "on", k), mv(ls1, "off", k))),
        ("d_H2_minus_pilot_d_4e-3 (shrinkage)", "d(X4 H2) - pilot d(4e-3), X3b seeds 0-9 (shrinkage)", "lunar",
         lambda k: dpair(x4v["L-on-4e-3"][k], x4v["L-off-4e-3"][k]), lambda k: d_vals(ls4, k)),
        ("d_H3_minus_pilot_d_2e-3 (shrinkage)", "d(X4 H3) - pilot d(2e-3), lr pilot seeds 0-9 (shrinkage)", "hopper",
         lambda k: dpair(x4v["H-on-2e-3"][k], x4v["H-off-2e-3"][k]), lambda k: d_vals(hs2, k)),
        ("x4_hopper_off2e-3_minus_stage1_hopper_off1e-3", "X4 Hopper SC-off(2e-3) - Stage 1 Hopper c1 N SC-off(1e-3)",
         "hopper", lambda k: x4_all("H-off-2e-3", k), lambda k: arm_all(s1N, "off", k)),
        ("x4_hopper_on2e-3_minus_stage1_hopper_off1e-3", "X4 Hopper SC-on(2e-3) - Stage 1 Hopper c1 N SC-off(1e-3)",
         "hopper", lambda k: x4_all("H-on-2e-3", k), lambda k: arm_all(s1N, "off", k)),
        ("x4_hopper_on2e-3_minus_stage1_hopper_on1e-3", "X4 Hopper SC-on(2e-3) - Stage 1 Hopper c1 N SC-on(1e-3)",
         "hopper", lambda k: x4_all("H-on-2e-3", k), lambda k: arm_all(s1N, "on", k)),
        ("x4_hopper_on2e-3_minus_lrconfirm_off5e-4", "X4 Hopper SC-on(2e-3) - lr-confirm SC-off(5e-4)", "hopper",
         lambda k: x4_all("H-on-2e-3", k), lambda k: arm_all(lrc, "off", k)),
    ]
    lab_welch = L("D", "pre-registered descriptive X4 contrast (unpaired Welch 95 % CI across seed sets, CI only)",
                  f"{D_X4} 'Descriptive (CI only)': unpaired Welch contrasts; {X4_ANALYSIS} descriptive_unpaired")
    for name, disp, task, fa, fb in X4W:
        G = const[task]["G_task"]
        per = {}
        for key in X4_WELCH_KEYS:
            va, vb = fa(key), fb(key)
            if len(va) < 2 or len(vb) < 2:
                continue
            w = welch(va, vb)
            e = {"label": "D", "label_basis": lab_welch, **w,
                 "d_pct": pct(w["diff"], G), "ci_pct": [pct(x, G) for x in w["ci"]]}
            per[key] = e
        if "undisc_auc" not in per:
            x4_not_evaluable.append({"id": disp, "reason": "an arm has fewer than 2 complete runs"})
            continue
        a0 = per["undisc_auc"]
        x4_contr.append({"id": f"x4 welch: {disp}", "kind": "x4_welch_unpaired", "task": task, "x4_name": name,
                         "type": "unpaired Welch 95 % CI across seed sets", "label": "D", "label_basis": lab_welch,
                         "endpoint": "undisc_auc (others under 'endpoints')", "n": [a0["n_a"], a0["n_b"]],
                         "d": a0["diff"], "ci": a0["ci"], "d_pct": a0["d_pct"], "ci_pct": a0["ci_pct"],
                         "endpoints": per, "interim": x4_interim, "x4_status": x4_counts_note})
    contrasts.extend(x4_contr)

    # per-arm entries [P] (every complete, audit-valid run of the arm; analyze_x4.py arm_means)
    x4_arms_out = {}
    for arm, (task, method, sc, lr, lag, K, pat) in X4_ARMS.items():
        J, G = const[task]["J_random"], const[task]["G_task"]
        rs = {s: runs[pat.format(s=s)] for s in X4_SEEDS}
        ok = [s for s in X4_SEEDS if rs[s]["status"] == "complete" and pat.format(s=s) not in invalid]
        eps = {}
        for key in X4_ENDPOINTS:
            v = np.array([x4v[arm][key][s] for s in ok], float)
            v = v[np.isfinite(v)]
            e = {"n": int(len(v)), "mean": float(v.mean()) if len(v) else float("nan"),
                 "sd": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
                 "se": float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")}
            if key != "disc_auc":
                e["norm_score"] = score(e["mean"], J, G)
                e["norm_score_se"] = 100 * e["se"] / G
            eps[key] = e
        u = [x4v[arm]["unstable"][s] for s in ok if math.isfinite(x4v[arm]["unstable"][s])]
        x4_arms_out[arm] = {
            "task": task, "method": method, "sc": sc, "actor_lr": lr, "lag": lag, "K": K, "cap": 1, "critic": "N",
            "run_glob": pat.replace("{s}", "*"), "seeds": "1000-1039", "eval_set": "confirm",
            "planned": len(X4_SEEDS), "complete_valid": len(ok), "seeds_complete_valid": ok,
            "failed_terminal": {rs[s]["run_id"]: rs[s]["status"] for s in X4_SEEDS if rs[s]["status"] in TERMINAL_FAIL},
            "pending": [rs[s]["run_id"] for s in X4_SEEDS
                        if rs[s]["status"] not in TERMINAL_FAIL + ("complete",)],
            "audit_invalid": [rs[s]["run_id"] for s in X4_SEEDS if pat.format(s=s) in invalid],
            "endpoints": eps,
            "instability": {"n": len(u), "n_unstable": int(sum(u)), "rate": float(np.mean(u)) if u else float("nan")},
            "label": "P", "label_basis": L("P", "descriptive arm means of a pre-registered X4 arm (every complete, "
                                                "audit-valid run of the arm)",
                                           f"{D_X4} 'Runs'; {X4_ANALYSIS} arm_means"),
            "interim": x4_interim}

    # ---- lr tables
    def lr_row(cid, lr, kind, flag=None, arms_only=None):
        c = cmap[cid]
        G, J = const[c["task"]]["G_task"], const[c["task"]]["J_random"]
        row = {"lr": lr, "cell": cid, "kind": kind, "n_pairs": c["n_pairs"], "eval_set": c["eval_set"],
               "seeds": f"{c['seeds']['first']}-{c['seeds']['last']}", "label_paired": c["label"]}
        if flag:
            row["flag"] = flag
        for key in ("undisc_auc", "final_return", "det_final_return"):
            e = c["endpoints"][key]
            for arm in ("off", "on"):
                if arms_only and arm != arms_only:
                    continue
                row[f"{key}_{arm}"] = {"mean": e["arms"][arm]["mean"], "se": e["arms"][arm]["se"],
                                       "norm_score": e["arms"][arm]["norm_score"],
                                       "norm_score_se": e["arms"][arm]["norm_score_se"]}
            if not arms_only:
                row[f"{key}_d_pct"] = {"mean": e["pct"]["mean"], "t_ci": e["pct"]["t_ci"], "label": e["label"]}
        for arm in ("off", "on"):
            if arms_only and arm != arms_only:
                continue
            row[f"unstable_{arm}"] = c["instability"]["rate"][arm]
        return row

    lr_tables = {}
    for task, grp in (("hopper", "hopper_sweep"), ("lunar", "lunar_sweep")):
        sweep = sorted([c for c in out_cells if c["group"] == grp], key=lambda c: c["lr"]["off"])
        rows = [lr_row(c["id"], c["lr"]["off"], "sweep (seeds 0-9, tuning eval)") for c in sweep]
        best = {}
        frozen = None
        for arm in ("off", "on"):
            for key in ("undisc_auc", "final_return", "det_final_return"):
                prereg = task == "hopper" and key == "undisc_auc"
                grid_rows = [r for r in rows if r["lr"] in LR_PILOT_GRID] if prereg else rows
                ms = [(r[f"{key}_{arm}"]["mean"], r[f"{key}_{arm}"]["se"], r["lr"]) for r in grid_rows]
                bm, bse, blr = max(ms)
                tied = sorted(lr for m, _, lr in ms if m >= bm - bse)
                ent = {"best_lr": blr, "best_mean": bm, "best_se": bse, "within_1se_of_best": tied,
                       "grid": [r["lr"] for r in grid_rows]}
                if prereg:
                    ent.update(L("P", "the frozen lr pilot selection rule of the lr follow-up, applied to the 4-lr "
                                      "pilot grid exactly as pre-registered (highest mean; lrs with mean >= best - "
                                      "SE(best) are tied; the smallest tied lr is chosen)",
                                 f"{D_LR} Stage L0; {LR_SEL}"))
                    ent["chosen_by_frozen_rule"] = tied[0]
                    all_ms = [(r[f"{key}_{arm}"]["mean"], r[f"{key}_{arm}"]["se"], r["lr"]) for r in rows]
                    bm5, bse5, blr5 = max(all_ms)
                    ent["same_best_and_ties_on_full_sweep_incl_X2"] = (
                        blr5 == blr and sorted(lr for m, _, lr in all_ms if m >= bm5 - bse5) == tied)
                else:
                    why = ("Lunar X3b has 'No test or decision rule' (X3_DESIGN.md)" if task == "lunar" else
                           "the pre-registered selection rule covers arm-mean AUC on the 4-lr pilot grid only")
                    ent.update(L("PH", f"best-lr selection not pre-specified for this endpoint / grid: {why}; "
                                       "X2 'changes no frozen decision' (X2_DESIGN.md)",
                                 f"{D_LR} Stage L0; {D_X2}; {D_X3} X3b"))
                best[f"{arm}|{key}"] = ent
                for r in rows:
                    r.setdefault("best_marks", [])
                    if r["lr"] == blr:
                        r["best_marks"].append(f"{arm}:{key} [{ent['label']}]")
                    if prereg and r["lr"] == ent["chosen_by_frozen_rule"]:
                        r["best_marks"].append(f"{arm}: lr* chosen by frozen rule [P]")
        if task == "hopper":
            sel = rd(LR_SEL)
            frozen = {"source": LR_SEL, "rule": sel.get("rule"), "grid": sel.get("grid"), "label": "P",
                      "note": "SC-on's highest pilot mean is at 2e-3, but 1e-3 lies within 1 SE of it and is the "
                              "smallest tied lr, so the frozen rule chose 1e-3 for the lr confirm (lr*_on). The "
                              "2.5e-4 row (X2) was not in the selection grid; on the 5-lr sweep it is never best or "
                              "tied, so it changes no mark.",
                      "arms": {}}
            for arm in ("off", "on"):
                sa, mine = sel["arms"][arm], best[f"{arm}|undisc_auc"]
                frozen["arms"][arm] = {
                    "stored_best_lr": float(sa["best_lr"]), "stored_ties": [float(x) for x in sa["ties"]],
                    "stored_chosen_lr": float(sa["chosen_lr"]), "stored_best_mean": sa["best_mean"],
                    "stored_best_se": sa["best_se"], "recomputed_best_lr": mine["best_lr"],
                    "recomputed_ties": mine["within_1se_of_best"], "recomputed_chosen_lr": mine["chosen_by_frozen_rule"],
                    "matches": (abs(float(sa["best_lr"]) - mine["best_lr"]) < 1e-12
                                and sorted(float(x) for x in sa["ties"]) == mine["within_1se_of_best"]
                                and abs(float(sa["chosen_lr"]) - mine["chosen_by_frozen_rule"]) < 1e-12
                                and abs(sa["best_mean"] - mine["best_mean"]) <= TOL * abs(sa["best_mean"])
                                and abs(sa["best_se"] - mine["best_se"]) <= TOL * abs(sa["best_se"]))}
                assert frozen["arms"][arm]["matches"], (arm, frozen["arms"][arm])
            assert frozen["arms"]["on"]["recomputed_chosen_lr"] == 1e-3 and frozen["arms"]["off"]["recomputed_chosen_lr"] == 5e-4
        large = []
        if task == "hopper":
            large.append(lr_row(x3, 5e-4, "large-n paired (X3a)", "different seed set (800-999) and confirm eval: "
                                "not comparable row-for-row with the 10-seed sweep"))
            large.append(lr_row(s1N, 1e-3, "large-n paired (Stage 1 F1)", "different seed set (300-499) and confirm "
                                "eval: not comparable row-for-row with the 10-seed sweep"))
            large.append(lr_row(lrc, 5e-4, "large-n arm only (lr confirm SC-off)", "seeds 500-699, confirm eval; "
                                "paired partner is SC-on at 1e-3 (different lr)", arms_only="off"))
            large.append(lr_row(lrc, 1e-3, "large-n arm only (lr confirm SC-on)", "seeds 500-699, confirm eval; "
                                "paired partner is SC-off at 5e-4 (different lr)", arms_only="on"))
        else:
            large.append(lr_row("np.lunar.tis_gae.L16.c1.N", 1e-3, "large-n paired (Stage 1 F1)",
                                "different seed set (300-379) and confirm eval: not comparable row-for-row with the "
                                "10-seed sweep"))
        lr_tables[task] = {"G_task": const[task]["G_task"], "J_random": const[task]["J_random"], "sweep_rows": rows,
                           "best_in_sweep": best, "large_n_rows": large,
                           "labels_scope": "sweep_rows only (seeds 0-9, tuning eval); large_n_rows carry their own "
                                           "label per row (label_paired, and per endpoint in *_d_pct.label); "
                                           "x4_rows are [P] (x4_rows_label)",
                           "x4_rows_label": "P",
                           "labels": ({"arm_means_auc_lr_pilot_grid_5e-4_to_4e-3": "P",
                                       "arm_means_auc_X2_2.5e-4": "E", "arm_means_final_det": "PH",
                                       "paired_d": "PH", "best_lr_auc_lr_pilot_grid": "P",
                                       "best_lr_other": "PH", "instability": "PH"}
                                      if task == "hopper" else
                                      {"arm_means_auc_final_det": "E", "paired_d_auc": "E",
                                       "paired_d_final_det": "PH", "instability": "PH", "best_lr": "PH"})}
        if frozen:
            lr_tables[task]["frozen_selection"] = frozen

    # X4 rows (kept apart from large_n_rows: a separate, pre-registered block on seeds 1000-1039, confirm eval)
    def x4_arm_row(arm, kind):
        A = x4_arms_out[arm]
        sc = A["sc"]
        row = {"lr": A["actor_lr"], "cell": None, "x4_arm": arm, "kind": kind, "n_pairs": A["complete_valid"],
               "n_is": "complete runs of this arm (arm-only row)", "eval_set": "confirm", "seeds": "1000-1039",
               "label_paired": "P", "flag": X4_FLAG, "x4": True, "interim": x4_interim}
        for key in ("undisc_auc", "final_return", "det_final_return"):
            e = A["endpoints"][key]
            row[f"{key}_{sc}"] = {"mean": e["mean"], "se": e["se"], "norm_score": e["norm_score"],
                                  "norm_score_se": e["norm_score_se"]}
        row[f"unstable_{sc}"] = A["instability"]
        return row

    def x4_pair_row(test, lr, kind):
        row = lr_row(x4c[test]["id"], lr, kind, X4_FLAG)
        row.update({"x4": True, "x4_test": test, "interim": x4_interim})
        return row

    for task, spec in (("lunar", [("arm", "L-off-1e-3", "large-n arm only (X4 SC-off, house-rule lr*_off; H1 "
                                                         "partner)"),
                                  ("arm", "L-off-2e-3", "large-n arm only (X4 SC-off, sensitivity arm; S1 partner)"),
                                  ("pair", "H2", "large-n paired (X4 H2)")]),
                       ("hopper", [("pair", "H3", "large-n paired (X4 H3)")])):
        rows = []
        for kind_, what, text in spec:
            if kind_ == "arm":
                if x4_arms_out[what]["complete_valid"] >= 2:
                    rows.append(x4_arm_row(what, text))
                continue
            if what in x4c:
                rows.append(x4_pair_row(what, x4c[what]["lr"]["on"], text))
                continue
            on, off = {"H2": ("L-on-4e-3", "L-off-4e-3"), "H3": ("H-on-2e-3", "H-off-2e-3")}[what]
            for arm in (off, on):           # pair not evaluable yet: arm-only rows where possible
                if x4_arms_out[arm]["complete_valid"] >= 2:
                    rows.append(x4_arm_row(arm, f"large-n arm only (X4 {arm}; {what} not evaluable yet)"))
        lr_tables[task]["x4_rows"] = rows
        lr_tables[task]["x4_rows_note"] = (f"{X4_FLAG}: pre-registered follow-up X4 (configs/next_phase_x4/"
                                          "X4_DESIGN.md). Arm-only rows hold every complete, audit-valid run of "
                                          "that arm; paired rows are the H2 / H3 cells (complete pairs)."
                                          + (" INTERIM: X4 runs not all terminal." if x4_interim else ""))

    # ---- speed vs final
    svf = []
    for c in out_cells:
        dirs = {k: c["endpoints"][k]["ci_direction"] for k in ("undisc_auc", "final_return", "det_final_return",
                                                               "return_at_50pct")}
        auc, fin, det = dirs["undisc_auc"], dirs["final_return"], dirs["det_final_return"]
        if auc == "+":
            if "-" in (fin, det):
                pat = "AUC gain with a final-return deficit (trade-off)"
            elif fin == "+" and det == "+":
                pat = "AUC and both final returns improve"
            elif "+" in (fin, det):
                pat = "AUC gain; one final return improves, the other is unresolved"
            else:
                pat = "speed-only (AUC gain; neither final CI excludes 0)"
        elif auc == "-":
            pat = "AUC harm"
        else:
            pat = "no AUC effect" + (" (but a final-return CI excludes 0)" if "+" in (fin, det) or "-" in (fin, det)
                                     else "")
        labs = {"auc": c["endpoints"]["undisc_auc"]["label"],
                "return_at_50pct": c["endpoints"]["return_at_50pct"]["label"],
                "final": c["endpoints"]["final_return"]["label"],
                "det_final": c["endpoints"]["det_final_return"]["label"], "pattern": "PH"}
        svf.append({"cell": c["id"], "label_auc": c["label"], "labels": labs,
                    "pattern_label_basis": L("PH", "joint classification of the signs of several unadjusted 95 % "
                                                   "CIs (AUC, final, det final) into speed-only / trade-off / both "
                                                   "improve; introduced in this consolidation, not in any design "
                                                   "document", f"{D_NP} section 5 (finals CI only); this script"),
                    "n_pairs": c["n_pairs"], "eval_set": c["eval_set"],
                    "auc": auc, "final": fin, "det_final": det, "return_at_50pct": dirs["return_at_50pct"],
                    "pattern": pat,
                    "d_pct": {k: c["endpoints"][k]["pct"]["mean"] for k in ("undisc_auc", "final_return",
                                                                            "det_final_return")}})
        if c["group"] == "x4":
            svf[-1].update({"interim": x4_interim, "x4_test": c["x4"]["test"], "x4_status": x4_counts_note})

    # ---- differences in presentation against the prior write-up (SC_CONCLUSIONS.md is not edited here)
    xr = cmap[x3]["instability"]["rate"]
    prior_notes = [{
        "where": "SC_CONCLUSIONS.md section 4.1, X3a table, row 'secondaries at 5e-4'",
        "prior_text": "instability 3 % / 3 %",
        "consolidated": f"{xr['off']['n_unstable']}/{xr['off']['n']} = {100 * xr['off']['rate']:.1f} % (SC-off) / "
                        f"{xr['on']['n_unstable']}/{xr['on']['n']} = {100 * xr['on']['rate']:.1f} % (SC-on)",
        "note": "consistent after integer rounding (2.5 % -> 3 %, results/next_phase_x3/analysis/x3.json "
                "arm_means rates 0.03 / 0.025); the rounding hides the 1-run difference. The consolidated tables "
                "use one decimal."}]

    # ---- cross-check against the stored analyses
    cc = crosscheck(cmap, meta, S, contrasts, welch_res, const, hs, sweep_pairs)

    # ---- X4 block: readings, the 'usable range' conditions, and the cross-check against analyze_x4's JSON
    x4 = x4_summary(x4c, x4_raw, x4_adj, x4_contr, x4_arms_out, x4_status, x4_not_evaluable, const, audit["x4"])
    x4_path = (ROOT / a.x4_results) if not Path(a.x4_results).is_absolute() else Path(a.x4_results)
    x4cc = x4_crosscheck(x4_path, x4c, meta, x4_contr, x4_arms_out, x4, x4_within_pairs)
    x4["crosscheck_summary"] = x4cc["summary"]
    for t, c in x4c.items():
        if "holm" in c:
            c["holm"]["verified_against_x4_results"] = x4cc["verified"].get(f"{t}.p_holm")
    if a.require_x4_complete:
        s = x4cc["summary"]
        if not s["present"]:
            fail(f"--require-x4-complete: {x4_path} does not exist; run the frozen scripts/next_phase/analyze_x4.py "
                 "first. Nothing written.")
        if s["stored_interim"] or s["stale"] or s["n_mismatch"] or s["n_skipped"]:
            fail(f"--require-x4-complete: X4 cross-check not clean (stored interim {s['stored_interim']}, stale "
                 f"{s['stale']}, mismatches {s['n_mismatch']}, skipped {s['n_skipped']}). Nothing written.")
        if audit["x4"]["n_invalid"] or not (audit["x4"]["manifest_sha256_matches"]
                                            and audit["x4"]["design_sha256_matches"]
                                            and audit["x4"]["analysis_sha256_matches"]):
            print("WARNING: X4 audit found problems; see audit.x4", file=sys.stderr)

    res = {"schema": SCHEMA,
           "description": "Consolidated LunarLander/Hopper control evidence (NP Stage 1, lr follow-up, X1, X2, X3, X4), "
                          "recomputed from raw run files; effects in raw units and in % of the PPO-random gap G_task.",
           "script": "scripts/consolidate/control_evidence.py",
           "auc_convention": AUC_CONVENTION,
           "label_scheme": {"C": "confirmatory: pre-registered Holm family F1-F3 (DESIGN.md section 5)",
                            "D": "pre-registered but descriptive (CI only): secondary endpoints, practical contrasts",
                            "P": "pre-registered lr follow-up (LR_DESIGN.md): the single lr test + CI-only "
                                 "secondaries, and its descriptive lr pilot selection table (Hopper arm-mean AUC "
                                 "at 5e-4..4e-3) with the frozen selection rule; and X4 (X4_DESIGN.md: Holm family "
                                 "H1-H3, sensitivity S1, CI-only secondaries, arm means)",
                            "E": "exploratory but specified before its runs: X1, X2, X3, the Z cells",
                            "PH": "post hoc: chosen after seeing results",
                            "source": "SC_CONCLUSIONS.md 'Labels'; per-cell/endpoint justification in label_basis"},
           "constants": const, "audit": audit, "cells": out_cells, "holm_families": holm_out,
           "contrasts": contrasts, "lr_tables": lr_tables, "speed_vs_final": svf,
           "label_notes": LABEL_NOTES, "prior_writeup_notes": prior_notes, "crosscheck": cc["rows"], "crosscheck_summary": cc["summary"],
           "crosscheck_mismatches": cc["mismatches"],
           "x4": x4, "x4_crosscheck": x4cc["rows"], "x4_crosscheck_mismatches": x4cc["mismatches"]}
    res = clean(res)
    with open(out_dir / "control_cells.json", "w") as f:
        json.dump(res, f, indent=1, allow_nan=False)
    (out_dir / "control_tables.md").write_text(tables_md(res))
    try:
        forest(res, out_dir)
    except Exception as e:  # noqa: BLE001
        print("figure skipped:", repr(e))
    print(f"cells: {len(out_cells)}; contrasts: {len(contrasts)}; cross-check rows: {len(cc['rows'])}, "
          f"mismatches: {len(cc['mismatches'])} (unexplained: "
          f"{sum(1 for m in cc['mismatches'] if not m.get('explanation'))})")
    s = x4cc["summary"]
    print(f"X4: {'INTERIM ' if x4_interim else ''}complete {x4_status['complete']}, failed "
          f"{x4_status['failed_terminal']}, pending {x4_status['pending']} / {x4_status['planned']}; cells "
          f"{sorted(x4c)}; not evaluable {[e['id'] for e in x4_not_evaluable]}; audit invalid "
          f"{audit['x4']['n_invalid']}; x4 cross-check: present {s['present']}, stale {s['stale']}, compared "
          f"{s['n_compared']}, mismatches {s['n_mismatch']}, skipped {s['n_skipped']}")
    for t, v in x4["tests"].items():
        print(f"  {t}: {v.get('reading')} d% {v.get('d_pct')} p_holm {v.get('p_holm')} p_unadj {v.get('p_unadjusted')}")
    print(f"total runtime {time.time() - t0:.0f}s (load {t_load:.0f}s, summaries {t_stats:.0f}s)")


# --------------------------------------------------------------------------------------------------- cross-check
# Explanations for stored-vs-recomputed differences, filled in after investigation (path prefix -> text).
EXPLAINED: dict[str, str] = {}


def crosscheck(cmap, meta, S, contrasts, welch_res, const, hs, sweep_pairs) -> dict:
    rows = []

    def add(source, path, stored, recomputed, note=None):
        if isinstance(stored, (list, tuple)):
            for i, (a, b) in enumerate(zip(stored, recomputed)):
                add(source, f"{path}[{i}]", a, b, note)
            if len(stored) != len(recomputed):
                rows.append({"source": source, "path": path + ".len", "stored": len(stored),
                             "recomputed": len(recomputed), "abs_diff": abs(len(stored) - len(recomputed)),
                             "rel_diff": 1.0, "ok": False})
            return
        s, r = num(stored), num(recomputed)
        if not math.isfinite(s) and not math.isfinite(r):
            ad, rel, ok = 0.0, 0.0, True
        else:
            ad = abs(s - r)
            rel = ad / max(abs(s), abs(r)) if max(abs(s), abs(r)) > 0 else 0.0
            ok = bool(ad <= TOL or rel <= TOL)
        row = {"source": source, "path": path, "stored": s, "recomputed": r, "abs_diff": ad, "rel_diff": rel, "ok": ok}
        if note:
            row["note"] = note
        rows.append(row)

    FIELDS = ("n", "mean", "median", "sd", "t_ci", "bootstrap_ci", "n_pos", "n_neg", "y_mean_over_delta")

    def summ(source, path, stored, mine, fields=FIELDS):
        for k in fields:
            if k in stored and k in mine:
                add(source, f"{path}.{k}", stored[k], mine[k])
        if "sign_flip" in stored:
            add(source, f"{path}.sign_flip.p", stored["sign_flip"]["p"], mine.get("sign_flip", {}).get("p"))

    # Stage 1
    src = STORED["stage1"]
    st1 = rd(src)
    for cell, se in st1["simple_effects"].items():
        c = cmap[f"np.{cell}"]
        summ(src, f"simple_effects[{cell}].primary", se["primary"], c["endpoints"]["undisc_auc"]["paired"])
        for k in ("disc_auc", "final_return", "return_at_50pct", "det_final_return"):
            summ(src, f"simple_effects[{cell}].secondary.{k}", se["secondary"][k], c["endpoints"][k]["paired"])
        summ(src, f"simple_effects[{cell}].secondary.unstable_paired_diff", se["secondary"]["unstable_paired_diff"],
             c["instability"]["paired_diff"])
        for arm in ("off", "on"):
            add(src, f"simple_effects[{cell}].secondary.unstable_rate.{arm}.rate",
                se["secondary"]["unstable_rate"][arm]["rate"], c["instability"]["rate"][arm]["rate"])
            add(src, f"simple_effects[{cell}].secondary.unstable_rate.{arm}.n",
                se["secondary"]["unstable_rate"][arm]["n"], c["instability"]["rate"][arm]["n"])
            add(src, f"simple_effects[{cell}].counts.{arm}.complete_valid", se["counts"][arm]["complete_valid"],
                c["arm_counts"][arm]["complete_valid"])
        for s, d in se["d_by_seed"].items():
            add(src, f"simple_effects[{cell}].d_by_seed[{s}]", d,
                meta[f"np.{cell}"]["values"]["undisc_auc"]["paired"]["d"].get(int(s), float("nan")))
    for fname in ("F1", "F3"):
        for m, t in st1[fname]["tests"].items():
            h = cmap[f"np.{m}"]["holm"]
            add(src, f"{fname}.tests[{m}].p", t["p"], h["p_mc"])
            add(src, f"{fname}.tests[{m}].p_holm", t["p_holm"], h["p_holm"])
            add(src, f"{fname}.tests[{m}].mean", t["mean"], cmap[f"np.{m}"]["endpoints"]["undisc_auc"]["paired"]["mean"])
    cons = {c["id"]: c for c in contrasts}
    for key, it in st1["interactions"].items():
        c = cons.get(f"F2: {key}") or cons[f"F2-excluded: {key}"]
        summ(src, f"interactions[{key}].primary", it["primary"], c["summary"])
        if key in st1["F2"]["tests"]:
            add(src, f"F2.tests[{key}].p_holm", st1["F2"]["tests"][key]["p_holm"], c["holm"]["p_holm"])
    for p in st1["practical"]:
        c = cons[f"practical: {p['contrast']}"]
        summ(src, f"practical[{p['contrast']}].primary", p["primary"], c["summary"])

    # lr follow-up
    src = STORED["lr_followup"]
    lf = rd(src)
    lc = cmap["lr.hopper.tis_gae.L4.c1.N.off5e-4.on1e-3"]
    summ(src, "primary", lf["primary"], lc["endpoints"]["undisc_auc"]["paired"])
    for arm in ("off", "on"):
        add(src, f"primary.arm_means.{arm}.mean_auc_complete_pairs", lf["primary"]["arm_means"][arm]["mean_auc_complete_pairs"],
            lc["endpoints"]["undisc_auc"]["arms"][arm]["mean"])
        add(src, f"primary.counts.{arm}.complete_valid", lf["primary"]["counts"][arm]["complete_valid"],
            lc["arm_counts"][arm]["complete_valid"])
        add(src, f"secondary.unstable_rate.{arm}.rate", lf["secondary"]["unstable_rate"][arm]["rate"],
            lc["instability"]["rate"][arm]["rate"])
    for s, d in lf["primary"]["d_by_seed"].items():
        add(src, f"primary.d_by_seed[{s}]", d,
            meta[lc["id"]]["values"]["undisc_auc"]["paired"]["d"].get(int(s), float("nan")))
    for k in ("disc_auc", "final_return", "return_at_50pct", "det_final_return"):
        summ(src, f"secondary.{k}", lf["secondary"][k], lc["endpoints"][k]["paired"])
    summ(src, "secondary.unstable_paired_diff", lf["secondary"]["unstable_paired_diff"], lc["instability"]["paired_diff"])
    for arm, nm in (("off", "tis_gae"), ("on", "tis_gae_sc")):
        for lrk, t in lf["pilot"]["selection"]["arms"][arm]["table"].items():
            cid = hs[float(lrk)]["id"]
            vv = meta[cid]["values"]["undisc_auc"][arm]
            for s, v in t["auc_by_seed"].items():
                add(src, f"pilot.selection.arms.{arm}.table[{lrk}].auc_by_seed[{s}]", v, vv[int(s)])
            x = np.array([vv[s] for s in range(10)], float)
            add(src, f"pilot.selection.arms.{arm}.table[{lrk}].mean", t["mean"], x.mean())
            add(src, f"pilot.selection.arms.{arm}.table[{lrk}].sd", t["sd"], x.std(ddof=1))
            add(src, f"pilot.selection.arms.{arm}.table[{lrk}].se", t["se"], x.std(ddof=1) / math.sqrt(len(x)))

    # X1
    src = STORED["x1"]
    xj = rd(src)
    xc, s1 = cmap["x1.hopper.tis_gae.L4.c1.Nplus"], cmap["np.hopper.tis_gae.L4.c1.N"]
    for k, e in xj["endpoints"].items():
        summ(src, f"endpoints.{k}.d_Nplus", e["d_Nplus"], xc["endpoints"][k]["paired"])
        summ(src, f"endpoints.{k}.d_N_stage1", e["d_N_stage1"], s1["endpoints"][k]["paired"])
        for nm, wkey in (("d_Nplus_minus_d_N", "d(X1, N+) - d(Stage 1, N)"),
                         ("Nplus_off_minus_N_on", "X1 N+ SC-off - Stage 1 N SC-on"),
                         ("Nplus_off_minus_N_off", "X1 N+ SC-off - Stage 1 N SC-off"),
                         ("Nplus_on_minus_N_on", "X1 N+ SC-on - Stage 1 N SC-on")):
            w = welch_res[wkey][k]
            for f in ("diff", "ci", "se", "df", "n_a", "n_b"):
                add(src, f"endpoints.{k}.{nm}.{f}", e[nm][f], w[f])
        for nm, (cc_, arm) in (("Nplus_off", (xc, "off")), ("Nplus_on", (xc, "on")), ("N_off", (s1, "off")),
                               ("N_on", (s1, "on"))):
            add(src, f"endpoints.{k}.arm_means.{nm}", e["arm_means"][nm], cc_["endpoints"][k]["arms"][arm]["mean"])

    # X3
    src = STORED["x3"]
    x3j = rd(src)
    x3c, lc_ = cmap["x3a.hopper.tis_gae.L4.c1.N.lr5e-4"], lc
    for k, e in x3j["x3a"]["endpoints"].items():
        if k == "unstable":
            mine_x3, mine_s1, mine_lr = (x3c["instability"]["paired_diff"], s1["instability"]["paired_diff"],
                                         lc_["instability"]["paired_diff"])
        elif k in EXTRA:
            mine_x3 = mine_s1 = mine_lr = None
        else:
            mine_x3, mine_s1, mine_lr = (x3c["endpoints"][k]["paired"], s1["endpoints"][k]["paired"],
                                         lc_["endpoints"][k]["paired"])
        if mine_x3 is None:       # return_at_10pct: recompute here from the same per-seed values (no stored p)
            for nm, cid in (("d_x3_5e-4", x3c["id"]), ("d_stage1_1e-3", s1["id"]),
                            ("d_lrconfirm_on1e-3_off5e-4", lc_["id"])):
                pr = meta[cid]["values"][k]["paired"]
                mine = ST.summarize(np.array([pr["d"][s] for s in pr["seeds"]]), flips=0)
                summ(src, f"x3a.endpoints.{k}.{nm}", e[nm], mine)
        else:
            summ(src, f"x3a.endpoints.{k}.d_x3_5e-4", e["d_x3_5e-4"], mine_x3)
            summ(src, f"x3a.endpoints.{k}.d_stage1_1e-3", e["d_stage1_1e-3"], mine_s1)
            summ(src, f"x3a.endpoints.{k}.d_lrconfirm_on1e-3_off5e-4", e["d_lrconfirm_on1e-3_off5e-4"], mine_lr)
        if k in EXTRA:
            continue
        for nm, wkey in (("d_x3_minus_d_stage1", "d(X3a, 5e-4) - d(Stage 1, 1e-3)"),
                         ("x3off_minus_lroff (both 5e-4, replication)", "X3a SC-off(5e-4) - lr-confirm SC-off(5e-4)"),
                         ("x3off5e-4_minus_s1off1e-3", "X3a SC-off(5e-4) - Stage 1 SC-off(1e-3)"),
                         ("x3on5e-4_minus_s1on1e-3", "X3a SC-on(5e-4) - Stage 1 SC-on(1e-3)"),
                         ("x3on5e-4_minus_lron1e-3", "X3a SC-on(5e-4) - lr-confirm SC-on(1e-3)"),
                         ("lroff5e-4_minus_s1off1e-3", "lr-confirm SC-off(5e-4) - Stage 1 SC-off(1e-3)"),
                         ("lron1e-3_minus_s1on1e-3", "lr-confirm SC-on(1e-3) - Stage 1 SC-on(1e-3)")):
            w = welch_res[wkey][k]
            for f in ("diff", "ci", "se", "df", "n_a", "n_b"):
                add(src, f"x3a.endpoints.{k}.{nm}.{f}", e[nm][f], w[f])
        for nm, (cc_, arm) in (("x3_off_5e-4", (x3c, "off")), ("x3_on_5e-4", (x3c, "on")), ("s1_off_1e-3", (s1, "off")),
                               ("s1_on_1e-3", (s1, "on")), ("lr_off_5e-4", (lc_, "off")), ("lr_on_1e-3", (lc_, "on"))):
            mine = (cc_["instability"]["rate"][arm]["rate"] if k == "unstable"
                    else cc_["endpoints"][k]["arms"][arm]["mean"])
            add(src, f"x3a.endpoints.{k}.arm_means.{nm}", e["arm_means"][nm], mine)
    for lrk, r in x3j["x3b"].items():
        c = cmap[f"lsweep.lunar.tis_gae.L16.c1.N.lr{lrk}"]
        add(src, f"x3b[{lrk}].n_off", r["n_off"], c["arm_counts"]["off"]["complete_valid"])
        add(src, f"x3b[{lrk}].n_on", r["n_on"], c["arm_counts"]["on"]["complete_valid"])
        for k in ("undisc_auc", "final_return", "det_final_return", "unstable"):
            for arm in ("off", "on"):
                if k == "unstable":
                    x = np.array([v for v in meta[c["id"]]["values"]["unstable"][arm].values() if math.isfinite(v)])
                    mm, se = x.mean(), x.std(ddof=1) / math.sqrt(len(x))
                else:
                    mm, se = c["endpoints"][k]["arms"][arm]["mean"], c["endpoints"][k]["arms"][arm]["se"]
                add(src, f"x3b[{lrk}].{k}_{arm}.mean", r[f"{k}_{arm}"]["mean"], mm)
                add(src, f"x3b[{lrk}].{k}_{arm}.se", r[f"{k}_{arm}"]["se"], se)
            mine = c["instability"]["paired_diff"] if k == "unstable" else c["endpoints"][k]["paired"]
            summ(src, f"x3b[{lrk}].{k}_d", r[f"{k}_d"], mine, ("mean", "t_ci", "n"))

    # Hopper sweep paired (X2 file) and per-seed table
    src = STORED["hopper_lr_paired"]
    hp = rd(src)
    for lrk, r in hp["per_lr"].items():
        c = cmap[hs[float(lrk)]["id"]]
        add(src, f"per_lr[{lrk}].off_mean", r["off_mean"], c["endpoints"]["undisc_auc"]["arms"]["off"]["mean"])
        add(src, f"per_lr[{lrk}].on_mean", r["on_mean"], c["endpoints"]["undisc_auc"]["arms"]["on"]["mean"])
        summ(src, f"per_lr[{lrk}].d", r["d"], c["endpoints"]["undisc_auc"]["paired"], ("n", "mean", "t_ci", "n_pos"))
    summ(src, "off_5e-4_minus_off_1e-3_paired", hp["off_5e-4_minus_off_1e-3_paired"],
         cons["paired: Hopper sweep SC-off(5e-4) - SC-off(1e-3), pilot seeds [undisc_auc]"]["summary"],
         ("n", "mean", "t_ci", "n_pos"))
    src = STORED["x2_lr_table"]
    for key, lst in rd(src).items():
        arm, lrk = key.split("|")
        vv = meta[hs[float(lrk)]["id"]]["values"]["undisc_auc"][arm]
        for s, v in enumerate(lst):
            add(src, f"{key}[seed {s}]", v, vv[s], "list position taken as seed 0-9 (hopper_lr_paired.py order)")

    # time course: d at 0.5 N equals the paired return_at_50pct mean (same interpolation)
    src = STORED["timecourse"]
    tc = rd(src)
    tmap = {"hopper.L4.c1.N (Stage 1, lr 1e-3)": "np.hopper.tis_gae.L4.c1.N",
            "hopper.L4.c1.W (Stage 1)": "np.hopper.tis_gae.L4.c1.W",
            "hopper.L4.c2.N K1024 (Stage 1)": "np.hopper.tis_gae.L4.c2.N",
            "hopper.L4.c1.N+ (X1)": "x1.hopper.tis_gae.L4.c1.Nplus",
            "hopper.L4.c1.N lr 5e-4 (X3a)": "x3a.hopper.tis_gae.L4.c1.N.lr5e-4",
            "lunar.L16.c1.N (Stage 1)": "np.lunar.tis_gae.L16.c1.N",
            "lunar.L16.c1.W (Stage 1)": "np.lunar.tis_gae.L16.c1.W"}
    i50 = [round(g, 6) for g in tc["grid_fraction_of_N"]].index(0.5)
    for nm, cid in tmap.items():
        if nm in tc["cells"]:
            add(src, f"cells[{nm}].n", tc["cells"][nm]["n"], cmap[cid]["endpoints"]["return_at_50pct"]["n_pairs"])
            add(src, f"cells[{nm}].d[t=0.5N]", tc["cells"][nm]["d"][i50],
                cmap[cid]["endpoints"]["return_at_50pct"]["paired"]["mean"],
                "time-course d at 0.5 N = paired return_at_50pct mean")

    mism = []
    for r in rows:
        if r["ok"]:
            continue
        exp = next((t for p, t in EXPLAINED.items() if f"{r['source']}:{r['path']}".startswith(p)), None)
        m = dict(r)
        m["explanation"] = exp
        mism.append(m)
    by_src = {}
    for r in rows:
        b = by_src.setdefault(r["source"], {"compared": 0, "mismatch": 0, "max_abs_diff": 0.0})
        b["compared"] += 1
        b["mismatch"] += (not r["ok"])
        b["max_abs_diff"] = max(b["max_abs_diff"], r["abs_diff"])
    return {"rows": rows, "mismatches": mism,
            "summary": {"tolerance": f"ok iff abs diff <= {TOL} or rel diff <= {TOL}", "by_source": by_src,
                        "n_compared": len(rows), "n_mismatch": len(mism),
                        "n_unexplained": sum(1 for m in mism if not m["explanation"])}}


# --------------------------------------------------------------------------------------------------- X4 summary
X4_OPERATIONALISATION = (
    "The design's 'usable range' conditions say 'worse' and 'not worse' without a numeric rule; this consolidation "
    "evaluates them mechanically on the AUC (primary endpoint) as: 'worse' = the 95 % CI of the contrast lies "
    "entirely below 0; 'not worse' = the 95 % CI's lower bound lies above -delta (non-inferiority at the frozen "
    "equivalence margin: Lunar 17.99, Hopper 56.51); condition 3 is the task's own equal-high-lr test (H2 Lunar, "
    "H3 Hopper) reading 'benefit'. 'Positive' for the lr x SC Welch contrasts = 95 % CI entirely above 0 (the point "
    "estimate is reported beside it). This operationalisation is introduced here, not in X4_DESIGN.md: the "
    "contrasts are pre-registered [D], the verdict thresholds are post hoc [PH], so every verdict and every wording "
    "it allows is '[D] contrasts; verdict threshold [PH]'. Each verdict is also given under alternative thresholds "
    "(point-estimate sign; for 'worse' also a point estimate beyond -delta) so that its dependence on the "
    "threshold is visible. Condition 3 uses the design's own 'benefit' reading of the task's equal-high-lr test [P] "
    "(stricter than the design's 'H2 or H3').")
X4_VERDICT_CAVEAT = ("[D] contrasts; verdict threshold [PH] (operationalised in this consolidation, not in "
                     "X4_DESIGN.md)")


def _ci_status(ci, rule: str, thr: float = 0.0) -> str:
    """'met' / 'not met' / 'not evaluable' for a CI against a rule ('below0', 'above_minus', 'above0')."""
    if ci is None or any(x is None or not math.isfinite(x) for x in ci):
        return "not evaluable"
    lo, hi = ci
    ok = {"below0": hi < 0, "above_minus": lo > -thr, "above0": lo > 0}[rule]
    return "met" if ok else "not met"


def _alt_thresholds(d, ci, rule: str, delta: float) -> dict:
    """The verdict of one usable-range / 'grows' condition under the threshold used (first key, '(used)') and
    under alternative readings of the design's word, so the dependence on the [PH] threshold is visible."""
    if d is None or ci is None or not math.isfinite(d):
        return {}
    used = _ci_status(ci, rule, delta)
    pe = lambda ok: "met" if ok else "not met"
    if rule == "below0":        # 'worse'
        return {"ci_entirely_below_0 (used)": used, "point_estimate_below_0": pe(d < 0),
                "point_estimate_below_minus_delta": pe(d < -delta)}
    if rule == "above_minus":   # 'not worse'
        return {"ci_lower_bound_above_minus_delta (used)": used, "point_estimate_at_least_0": pe(d >= 0),
                "ci_not_entirely_below_0": pe(ci[1] >= 0)}
    return {"ci_entirely_above_0 (used)": used, "point_estimate_above_0": pe(d > 0)}   # 'positive'


def x4_summary(x4c, x4_raw, x4_adj, x4_contr, x4_arms_out, x4_status, not_eval, const, x4audit) -> dict:
    con = {k["x4_name"]: k for k in x4_contr}
    tests = {}
    for t, role, on, off, desc in X4_TESTS:
        task = X4_ARMS[on][0]
        c = x4c.get(t)
        e = {"description": desc, "role": role, "task": task, "arms": {"on": on, "off": off},
             "lr": {"on": X4_ARMS[on][3], "off": X4_ARMS[off][3]}, "delta": const[task]["delta"], "label": "P",
             "cell": c["id"] if c else None, "evaluable": c is not None, "interim": x4_status["interim"]}
        if c:
            a = c["endpoints"]["undisc_auc"]
            e.update({"n_pairs": c["n_pairs"], "d": a["paired"]["mean"], "t_ci": a["paired"]["t_ci"],
                      "bootstrap_ci": a["paired"]["bootstrap_ci"], "d_pct": a["pct"]["mean"],
                      "ci_pct": a["pct"]["t_ci"], "ci_direction": a["ci_direction"],
                      "secondaries": {k: ({"d_pct": c["endpoints"][k]["pct"]["mean"],
                                           "ci_pct": c["endpoints"][k]["pct"]["t_ci"]} if "pct" in c["endpoints"][k]
                                          else {"d": c["endpoints"][k]["paired"]["mean"],
                                                "ci": c["endpoints"][k]["paired"]["t_ci"]})
                                      | {"label": c["endpoints"][k]["label"]}
                                      for k in X4_ENDPOINTS[1:]},
                      "unstable_paired_diff": {"d": c["instability"]["paired_diff"].get("mean"),
                                               "ci": c["instability"]["paired_diff"].get("t_ci"),
                                               "label": c["instability"]["label"]}})
        if role == "test":
            e["p_raw"], e["p_holm"] = x4_raw[t], x4_adj[t]
            e["reading"] = c["x4"]["reading"] if c else ["not evaluable"]
        else:
            e["p_unadjusted"] = c["x4"]["p_unadjusted"] if c else float("nan")
            e["ci_includes_0"] = (e["ci_direction"] == "0") if c else None
            e["reading"] = (["reported beside H1 (pre-registered sensitivity; no reading of its own)"] if c
                            else ["not evaluable"])
        tests[t] = e

    r = {t: tests[t]["reading"] for t in X4_FAMILY}
    s1_inc0 = tests["S1"].get("ci_includes_0")
    caveat = ("depends on SC-off's tie-broken lr (S1 CI includes 0)" if s1_inc0 else
              None if s1_inc0 is False else "S1 not evaluable: the H1 caveat cannot be decided yet")
    wording = []

    def W(test, text, cav=None, label="P", verdict_label=None):
        wording.append({"from": test, "wording": text, "caveat": cav, "label": label}
                       | ({"verdict_label": verdict_label} if verdict_label else {}))

    if "benefit" in r["H1"]:
        W("H1", "with each arm at its house-rule lr, SC-on outperforms SC-off on Lunar", caveat)
    if "equivalent" in r["H1"]:
        W("H1", "with each arm at its house-rule lr, SC-on and SC-off are equivalent on Lunar", caveat)
    if "benefit" in r["H2"]:
        W("H2", "at this step size (4x the default; Lunar 4e-3), SC-on outperforms SC-off on fresh seeds")
    if "benefit" in r["H3"]:
        W("H3", "at this step size (2x the default; Hopper 2e-3), SC-on outperforms SC-off on fresh seeds")
    grow = {}
    for task, name in (("lunar", "d_H2_minus_d_stage1_lunar_c1N (lr x SC)"),
                       ("hopper", "d_H3_minus_d_stage1_hopper_c1N (lr x SC)")):
        k = con.get(name)
        st = _ci_status(k["ci"] if k else None, "above0")
        grow[task] = {"contrast": name, "label": "D", "verdict_label": "PH", "caveat": X4_VERDICT_CAVEAT,
                      "status": st, "threshold_used": "95 % CI entirely above 0",
                      "d": k["d"] if k else None, "ci": k["ci"] if k else None,
                      "d_pct": k["d_pct"] if k else None, "ci_pct": k["ci_pct"] if k else None,
                      "point_estimate_positive": (k["d"] > 0) if k else None,
                      "alternative_thresholds": _alt_thresholds(k["d"] if k else None, k["ci"] if k else None,
                                                                "above0", const[task]["delta"])}
    both = "benefit" in r["H2"] and "benefit" in r["H3"]
    if both:
        W("H2 and H3", "on both tasks, SC's advantage is positive at a step size above the default")
        if all(g["status"] == "met" for g in grow.values()):
            W("H2 and H3 + Welch lr x SC contrasts", "the advantage grows with the step size (descriptive)",
              X4_VERDICT_CAVEAT, label="D", verdict_label="PH")
    worded = {"H1": ("benefit", "equivalent"), "H2": ("benefit",), "H3": ("benefit",)}
    no_wording = [{"from": t, "reading": r[t]} for t in X4_FAMILY if not any(x in r[t] for x in worded[t])]

    def cond(num_, text, basis, status, k=None, ci=None, rule=None, delta=None):
        out = {"condition": num_, "text": text, "basis": basis, "status": status, "label": "D"}
        if k is not None:
            out.update({"d": k.get("d"), "ci": k.get("ci"), "d_pct": k.get("d_pct"), "ci_pct": k.get("ci_pct")})
        if ci is not None:
            out.update(ci)
        if rule is not None:        # conditions 1-2: [D] contrast, threshold introduced here [PH]
            out.update({"verdict_label": "PH", "caveat": X4_VERDICT_CAVEAT,
                        "alternative_thresholds": _alt_thresholds(out.get("d"), out.get("ci"), rule, delta)})
        else:                       # condition 3: the design's own 'benefit' reading of a [P] test
            out.update({"label": "P", "verdict_label": "P",
                        "caveat": "the design's 'benefit' reading of the task's equal-high-lr test (Holm, X4)"})
        return out

    def ctx(name, text):
        """A context contrast shown under a task's usable-range block (not a condition)."""
        k = con.get(name)
        if k is None:
            return {"contrast": name, "text": text, "evaluable": False}
        return {"contrast": name, "text": text, "label": "D", "evaluable": True, "d": k["d"], "ci": k["ci"],
                "d_pct": k["d_pct"], "ci_pct": k["ci_pct"],
                "endpoints_pct": {e: {"d_pct": v["d_pct"], "ci_pct": v["ci_pct"]}
                                  for e, v in k["endpoints"].items() if "d_pct" in v}}

    dl, dh = const["lunar"]["delta"], const["hopper"]["delta"]
    w_l = con.get("lunar_off4e-3_minus_off1e-3")
    w_hoff = con.get("x4_hopper_off2e-3_minus_stage1_hopper_off1e-3")
    w_hon = con.get("x4_hopper_on2e-3_minus_stage1_hopper_off1e-3")
    h1 = tests["H1"]
    usable = {
        "lunar": [
            cond(1, "SC-off at the high lr (4e-3) is worse than SC-off at its house-rule lr (1e-3)",
                 "paired within-seed X4 contrast off@4e-3 - off@1e-3, AUC: 95 % CI below 0",
                 _ci_status(w_l["ci"] if w_l else None, "below0"), w_l, rule="below0", delta=dl),
            cond(2, "SC-on at the high lr (4e-3) is not worse than SC-off at its house-rule lr (1e-3)",
                 f"H1 AUC: 95 % t CI lower bound > -delta (-{dl:.2f})",
                 _ci_status(h1.get("t_ci"), "above_minus", dl), None,
                 {"d": h1.get("d"), "ci": h1.get("t_ci"), "d_pct": h1.get("d_pct"), "ci_pct": h1.get("ci_pct")},
                 rule="above_minus", delta=dl),
            cond(3, "the equal-high-lr test shows a benefit", "H2 reading includes 'benefit'",
                 "not evaluable" if r["H2"] == ["not evaluable"] else ("met" if "benefit" in r["H2"] else "not met"),
                 None, {"reading": r["H2"]}),
        ],
        "hopper": [
            cond(1, "SC-off at the high lr (2e-3) is worse than SC-off at its reference lr (Stage 1, 1e-3: its best large-n AUC; the house-rule lr is 5e-4)",
                 "Welch X4 off@2e-3 - Stage 1 off@1e-3, AUC: 95 % CI below 0",
                 _ci_status(w_hoff["ci"] if w_hoff else None, "below0"), w_hoff, rule="below0", delta=dh),
            cond(2, "SC-on at the high lr (2e-3) is not worse than SC-off at its reference lr (Stage 1 off@1e-3)",
                 f"Welch X4 on@2e-3 - Stage 1 off@1e-3, AUC: 95 % CI lower bound > -delta (-{dh:.2f})",
                 _ci_status(w_hon["ci"] if w_hon else None, "above_minus", dh), w_hon, rule="above_minus",
                 delta=dh),
            cond(3, "the equal-high-lr test shows a benefit", "H3 reading includes 'benefit'",
                 "not evaluable" if r["H3"] == ["not evaluable"] else ("met" if "benefit" in r["H3"] else "not met"),
                 None, {"reading": r["H3"]}),
        ]}
    # context (not conditions): SC-on at the high lr against SC-on at the default 1e-3 (Stage 1), so that 'widens'
    # is not read as 'SC-on is unaffected by the higher lr'
    context = {
        "lunar": [ctx("x4_lunar_on4e-3_minus_stage1_lunar_c1N_on1e-3",
                      "SC-on at the high lr (X4, 4e-3) - SC-on at the default lr (Stage 1 c1 N, 1e-3), Welch")],
        "hopper": [ctx("x4_hopper_on2e-3_minus_stage1_hopper_on1e-3",
                       "SC-on at the high lr (X4, 2e-3) - SC-on at the default lr (Stage 1 c1 N, 1e-3), Welch")]}

    def magnitude_note(task, k, delta):
        """Size of condition 1 (SC-off's loss at the high lr) on the common scale: AUC against the margin, finals."""
        if k is None or not k.get("endpoints"):
            return None
        e = {x: k["endpoints"][x] for x in ("undisc_auc", "final_return", "det_final_return") if x in k["endpoints"]}
        a = e["undisc_auc"]
        inside = abs(a["d" if "d" in a else "diff"]) < delta
        txt = (f"SC-off's AUC loss at the high lr is {a['d_pct']:+.1f} % of the gap "
               f"[{a['ci_pct'][0]:+.1f}, {a['ci_pct'][1]:+.1f}]; its point estimate is "
               + ("inside" if inside else "outside") + f" the +-delta margin (+-5 % of the gap, +-{delta:.2f})")
        fin = [f"{lab} {e[x]['d_pct']:+.1f} % [{e[x]['ci_pct'][0]:+.1f}, {e[x]['ci_pct'][1]:+.1f}]"
               for x, lab in (("final_return", "final stochastic"), ("det_final_return", "det final")) if x in e]
        if fin:
            txt += "; the finals: " + ", ".join(fin)
            if inside:
                txt += " (the degradation is carried by the final returns, not the AUC)"
        return {"auc_point_estimate_inside_margin": inside, "text": txt}

    usable_out = {}
    for task, cs in usable.items():
        allm = all(c["status"] == "met" for c in cs)
        usable_out[task] = {"conditions": cs, "all_met": allm,
                            "status": "met" if allm else ("not evaluable" if any(c["status"] == "not evaluable"
                                                                                 for c in cs) else "not met"),
                            "wording_allowed_descriptively": allm,
                            "wording": f"SC widens the usable step-size range on {TASKNAME[task]} (descriptive; a "
                                       "statement about these lrs only)", "label": "D", "verdict_label": "PH",
                            "caveat": X4_VERDICT_CAVEAT,
                            "context": context[task],
                            "condition1_magnitude": magnitude_note(task, w_l if task == "lunar" else w_hoff,
                                                                   const[task]["delta"])}
    if any(u["all_met"] for u in usable_out.values()):
        W("usable-range conditions", "; ".join(u["wording"] for u in usable_out.values() if u["all_met"]),
          X4_VERDICT_CAVEAT, label="D", verdict_label="PH")

    return {
        "design": D_X4, "analysis_script": X4_ANALYSIS, "frozen_manifest": str(X4_MAN.relative_to(ROOT)),
        "status": "pre-registered follow-up [P]", "interim": x4_status["interim"], "run_status": x4_status,
        "interim_note": ("INTERIM: some X4 runs are not terminal; every X4 number and reading is an interim look, "
                         "descriptive only (X4_DESIGN.md 'Interim looks'); n is fixed at 40 and does not depend on "
                         "it." if x4_status["interim"] else "all 240 X4 runs are terminal"),
        "label_mapping": {"H1-H3 AUC": "P (Holm over the X4 family, size 3)", "H1-H3 secondaries": "P (CI only)",
                          "S1": "P (pre-registered sensitivity, outside the family; unadjusted p)",
                          "within-seed Lunar SC-off lr contrasts": "D (CI only)",
                          "Welch contrasts across seed sets": "D (CI only)", "arm means": "P (descriptive)",
                          "usable-range conditions, 'grows with step size'":
                              "D contrasts; verdict threshold PH (operationalised in this consolidation); "
                              "condition 3 = P reading"},
        "holm_family": {"name": "X4", "members": list(X4_FAMILY), "holm_size": len(X4_FAMILY),
                        "holm_size_frozen": 3, "alpha": X4_ALPHA, "label": "P",
                        "endpoint": "undisc_auc (paired d = SC-on - SC-off, each arm at its lr)",
                        "p_raw": x4_raw, "p_holm": x4_adj,
                        "rule": "Holm over the fixed family of 3; a member with < 3 complete pairs enters as p = 1",
                        "source": f"{D_X4} 'Family X4'; {X4_ANALYSIS} holm_fixed"},
        "tests": tests, "readings_rule": "benefit / harm: Holm p < 0.05 with the sign of d; equivalent: 95 % t CI "
                                         "inside +-delta (may co-occur); else inconclusive; < 3 pairs: not evaluable",
        "allowed_wording": wording, "readings_without_wording": no_wording, "grows_with_step_size": grow, "usable_range": usable_out,
        "operationalisation": X4_OPERATIONALISATION, "arms": x4_arms_out, "not_evaluable": not_eval,
        "audit": {k: x4audit[k] for k in ("checked", "n_invalid", "manifest_sha256_matches", "design_sha256_matches",
                                          "analysis_sha256_matches")} | {"full": "audit.x4"}}


TASKNAME = {"lunar": "LunarLander", "hopper": "Hopper"}


def x4_crosscheck(path: Path, x4c, meta, x4_contr, x4_arms_out, x4, within_pairs) -> dict:
    """Compare every X4 number with the frozen analyze_x4.py output (when it exists).  Entries are compared only on
    the same seed set; a JSON made from a different set of terminal runs is 'stale' and such entries are skipped."""
    rel = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    rows, skipped, verified = [], [], {}
    summary = {"file": rel, "present": path.exists(), "stale": None, "stored_interim": None, "n_compared": 0,
               "n_mismatch": 0, "n_skipped": 0, "tolerance": f"ok iff abs diff <= {TOL} or rel diff <= {TOL}"}
    if not path.exists():
        summary["note"] = ("X4 analysis JSON not found: no cross-check. Produce it with the frozen "
                           "scripts/next_phase/analyze_x4.py (default output results/next_phase_x4/analysis/x4.json)")
        return {"rows": [], "mismatches": [], "verified": {}, "summary": summary}
    st = json.loads(path.read_text())
    summary["sha256"] = sha256(path)
    summary["stored_interim"] = bool(st.get("interim"))

    def add(p, stored, mine):
        if isinstance(stored, (list, tuple)):
            mine = list(mine) if mine is not None else [None] * len(stored)
            oks = [add(f"{p}[{i}]", x, y) for i, (x, y) in enumerate(zip(stored, mine))]
            if len(stored) != len(mine):
                rows.append({"source": rel, "path": p + ".len", "stored": len(stored), "recomputed": len(mine),
                             "abs_diff": abs(len(stored) - len(mine)), "rel_diff": 1.0, "ok": False})
                oks.append(False)
            return all(oks)
        s_, r_ = num(stored), num(mine)
        if not math.isfinite(s_) and not math.isfinite(r_):
            ad, rl, ok = 0.0, 0.0, True
        elif not math.isfinite(s_) or not math.isfinite(r_):
            ad, rl, ok = float("inf"), float("inf"), False
        else:
            ad = abs(s_ - r_)
            rl = ad / max(abs(s_), abs(r_)) if max(abs(s_), abs(r_)) > 0 else 0.0
            ok = bool(ad <= TOL or rl <= TOL)
        rows.append({"source": rel, "path": p, "stored": s_, "recomputed": r_, "abs_diff": ad, "rel_diff": rl,
                     "ok": ok})
        return ok

    def addstr(p, stored, mine):
        ok = stored == mine
        rows.append({"source": rel, "path": p, "stored": stored, "recomputed": mine, "ok": ok})
        return ok

    # run sets: stale if the stored analysis saw other terminal runs than this consolidation
    mine_counts = {arm: {"n": A["complete_valid"], "failed": len(A["failed_terminal"]), "pending": len(A["pending"]),
                         "audit_excluded": len([x for x in A["audit_invalid"]])} for arm, A in x4_arms_out.items()}
    stored_counts = {arm: {"n": st["n"].get(arm), "failed": len(st["failed"].get(arm, {})),
                           "pending": st["pending"].get(arm, 0),
                           "audit_excluded": len(st.get("audit_excluded", {}).get(arm, {}))} for arm in X4_ARMS}
    stale = any(mine_counts[a][k] != stored_counts[a][k] for a in X4_ARMS for k in ("n", "failed", "pending"))
    summary.update({"stale": stale, "run_counts_here": mine_counts, "run_counts_stored": stored_counts})

    FIELDS = ("n", "mean", "median", "sd", "t_ci", "bootstrap_ci", "n_pos", "n_neg", "y_mean_over_delta")

    def summ(p, stored, mine, seeds_stored, seeds_mine, with_p=False) -> bool:
        if [int(s) for s in seeds_stored] != [int(s) for s in seeds_mine]:
            skipped.append({"path": p, "reason": f"different seed set (stored n = {len(seeds_stored)}, here "
                                                 f"n = {len(seeds_mine)})"})
            return False
        ok = True
        for k in FIELDS:
            if k in stored and k in mine:
                ok &= add(f"{p}.{k}", stored[k], mine[k])
        if with_p and "sign_flip" in stored:
            ok &= add(f"{p}.sign_flip.p", stored["sign_flip"]["p"], mine.get("sign_flip", {}).get("p"))
        return ok

    def missing(p, have_stored, have_mine):
        if have_stored == have_mine:
            addstr(f"{p}.evaluable", have_stored, have_mine)
        elif stale:
            skipped.append({"path": p, "reason": "evaluable in one file only; stored JSON is stale"})
        else:
            addstr(f"{p}.evaluable", have_stored, have_mine)

    auc_same = {}
    for t, role, on, off, _ in X4_TESTS:
        blk = st["tests"] if role == "test" else st["sensitivity"]
        ent, c = blk.get(t, {}), x4c.get(t)
        eps = ent.get("endpoints", {})
        missing(f"{'tests' if role == 'test' else 'sensitivity'}.{t}.undisc_auc", "undisc_auc" in eps, c is not None)
        if c is None or "undisc_auc" not in eps:
            auc_same[t] = c is None and "undisc_auc" not in eps
            continue
        cid = c["id"]
        for key, sm in eps.items():
            p = f"{'tests' if role == 'test' else 'sensitivity'}.{t}.endpoints.{key}"
            seeds_m = meta[cid]["values"][key]["paired"]["seeds"]
            mine = c["instability"]["paired_diff"] if key == "unstable" else c["endpoints"][key]["paired"]
            same = summ(p, sm, mine, sm.get("seeds", []), seeds_m, with_p=(key == "undisc_auc"))
            if key == "undisc_auc":
                auc_same[t] = [int(s) for s in sm.get("seeds", [])] == seeds_m
            if [int(s) for s in sm.get("seeds", [])] != seeds_m:
                continue
            if key == "unstable":
                v = meta[cid]["values"]["unstable"]
                add(f"{p}.arm_mean_a", sm["arm_mean_a"], float(np.mean([v["on"][s] for s in seeds_m])))
                add(f"{p}.arm_mean_b", sm["arm_mean_b"], float(np.mean([v["off"][s] for s in seeds_m])))
                continue
            add(f"{p}.arm_mean_a", sm["arm_mean_a"], c["endpoints"][key]["arms"]["on"]["mean"])
            add(f"{p}.arm_mean_b", sm["arm_mean_b"], c["endpoints"][key]["arms"]["off"]["mean"])
            if "pct_of_gap" in sm:
                add(f"{p}.pct_of_gap.mean", sm["pct_of_gap"]["mean"], c["endpoints"][key]["pct"]["mean"])
                add(f"{p}.pct_of_gap.t_ci", sm["pct_of_gap"]["t_ci"], c["endpoints"][key]["pct"]["t_ci"])
        if not stale and "sensitivity_worst_rank" in ent:
            wr, mw = ent["sensitivity_worst_rank"], c["x4"]["sensitivity_worst_rank"]
            for k in ("n", "mean_rank_diff"):
                if k in wr:
                    add(f"{t}.sensitivity_worst_rank.{k}", wr[k], mw.get(k))
            if "sign_flip" in wr:
                add(f"{t}.sensitivity_worst_rank.sign_flip.p", wr["sign_flip"]["p"], mw.get("sign_flip", {}).get("p"))
        if role == "sensitivity" and auc_same.get(t):
            add(f"sensitivity.{t}.p_unadjusted", ent.get("p_unadjusted"), c["x4"].get("p_unadjusted"))
    if all(auc_same.get(t) for t in X4_FAMILY):
        for t in X4_FAMILY:
            ent = st["tests"].get(t, {})
            ok1 = add(f"tests.{t}.p_raw", ent.get("p_raw"), x4["tests"][t]["p_raw"])
            ok2 = add(f"tests.{t}.p_holm", ent.get("p_holm"), x4["tests"][t]["p_holm"])
            ok3 = addstr(f"tests.{t}.reading", ent.get("reading"), x4["tests"][t]["reading"])
            verified[f"{t}.p_holm"] = bool(ok1 and ok2 and ok3)
    else:
        skipped.append({"path": "tests.*.p_holm / reading", "reason": "an H1-H3 primary has a different seed set"})

    con = {k["x4_name"]: k for k in x4_contr}
    for name, blk in st.get("within_seed_descriptive", {}).items():
        k = con.get(name)
        missing(f"within_seed_descriptive.{name}", "undisc_auc" in blk, k is not None)
        if k is None:
            continue
        for key, sm in blk.items():
            if key in k["endpoints"]:
                summ(f"within_seed_descriptive.{name}.{key}", sm, k["endpoints"][key]["summary"],
                     sm.get("seeds", []), within_pairs[(name, key)]["seeds"])
    for key, blk in st.get("descriptive_unpaired", {}).items():
        for name, w in blk.items():
            k = con.get(name)
            have_s = w.get("diff") is not None and math.isfinite(num(w.get("diff")))
            e = k["endpoints"].get(key) if k else None
            if not have_s or e is None:
                missing(f"descriptive_unpaired.{key}.{name}", have_s, e is not None)
                continue
            if (w["n_a"], w["n_b"]) != (e["n_a"], e["n_b"]):
                skipped.append({"path": f"descriptive_unpaired.{key}.{name}",
                                "reason": f"different n (stored {w['n_a']}/{w['n_b']}, here {e['n_a']}/{e['n_b']})"})
                continue
            for f in ("diff", "ci", "se", "df", "n_a", "n_b"):
                add(f"descriptive_unpaired.{key}.{name}.{f}", w[f], e[f])
            if "pct_of_gap" in w:
                add(f"descriptive_unpaired.{key}.{name}.pct_of_gap.diff", w["pct_of_gap"]["diff"], e["d_pct"])
                add(f"descriptive_unpaired.{key}.{name}.pct_of_gap.ci", w["pct_of_gap"]["ci"], e["ci_pct"])
    for arm, am in st.get("arm_means", {}).items():
        A = x4_arms_out[arm]
        if st["n"].get(arm) != A["complete_valid"]:
            skipped.append({"path": f"arm_means.{arm}", "reason": "different number of complete runs"})
            continue
        add(f"n[{arm}]", st["n"].get(arm), A["complete_valid"])
        for key in ("undisc_auc", "final_return", "det_final_return", "return_at_10pct", "return_at_50pct",
                    "disc_auc"):
            add(f"arm_means.{arm}.{key}", am.get(key), A["endpoints"][key]["mean"])
        add(f"arm_means.{arm}.unstable", am.get("unstable"), A["instability"]["rate"])

    mism = [dict(r, explanation=None) for r in rows if not r["ok"]]
    summary.update({"n_compared": len(rows), "n_mismatch": len(mism), "n_skipped": len(skipped),
                    "skipped": skipped,
                    "max_abs_diff": max([r["abs_diff"] for r in rows if "abs_diff" in r and math.isfinite(r["abs_diff"])]
                                        or [0.0])})
    return {"rows": rows, "mismatches": mism, "verified": verified, "summary": summary}


# ---------------------------------------------------------------------------------------------------- markdown
TIERS = ("C", "P", "D", "E", "PH")


def f1(x, nd=1, sign=True):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def pfmt(p):
    if p is None or (isinstance(p, float) and not math.isfinite(p)):
        return "–"
    return f"{p:.2g}"


def dci(m, ci, nd=1):
    if m is None:
        return "–"
    return f"{f1(m, nd)} [{f1(ci[0], nd)}, {f1(ci[1], nd)}]"


def short(c):
    lr = c["lr"]
    lrs = f"lr {lr_tag(lr['off'])}" if lr["off"] == lr["on"] else f"lr off {lr_tag(lr['off'])} / on {lr_tag(lr['on'])}"
    return f"{c['task']} {c['algo']} L{c['lag']} c{c['cap']} {c['critic']}, {lrs}"


def tables_md(res: dict) -> str:
    C = res["constants"]
    o = ["# Consolidated control evidence (LunarLander-v3, Hopper-v5)", "",
         "Generated by `scripts/consolidate/control_evidence.py` from raw run files; every number is in "
         "`results/consolidated/control_cells.json` (schema `control_evidence_v1`). Effects d = SC-on − SC-off, "
         "paired by seed, 95 % paired-t CIs. **%** = 100·d / G_task with G_task = median fresh-PPO AUC − J_random "
         f"(Lunar {C['lunar']['G_task']:.1f}, Hopper {C['hopper']['G_task']:.1f}; = 20 δ). The same G_task scales "
         "AUC, final (stochastic) return and deterministic final return. Labels: [C] confirmatory, [P] pre-registered "
         "follow-ups (lr follow-up; X4), [D] pre-registered descriptive, [E] exploratory specified before the runs, [PH] post hoc; the "
         "label of each effect is in brackets after it when it differs from the row's label.", "",
         "Eval: `confirm` = 100 final + 20 deterministic episodes (confirmatory eval seeds); `tuning` = 20 final + 5 "
         "deterministic episodes (pilot/tuning eval seeds). Instability: "
         "sc_rl.next_phase.stats.unstable (DESIGN.md §5).", "",
         "AUC convention: " + res["auc_convention"], ""]
    X = res["x4"]
    if X["interim"]:
        rs = X["run_status"]
        o[1:1] = ["", "> **⚠ INTERIM — X4 IS NOT COMPLETE.** Of the 240 pre-registered X4 runs, "
                  f"{rs['complete']} are complete, {rs['failed_terminal']} failed and **{rs['pending']} are not "
                  "terminal** (" + ", ".join(f"{k} {v['complete']}/{v['planned']}" for k, v in rs["by_arm"].items())
                  + "). Every X4 row below (marked **INTERIM**) is an interim look: descriptive only "
                  "(X4_DESIGN.md 'Interim looks'), not a result. Re-run `scripts/consolidate/control_evidence.py "
                  "--require-x4-complete` after the X4 runs finish and the frozen analyze_x4.py has written "
                  "results/next_phase_x4/analysis/x4.json.", ""]
    # T1
    o += ["## T1. Master table (grouped by the label of the AUC effect)", "",
          "| label | cell | eval | n | AUC d [CI] raw | AUC d % [CI] | final d % [CI] | det final d % [CI] | "
          "unstable off / on |", "|---|---|---|---|---|---|---|---|---|"]
    for t in TIERS:
        cs = [c for c in res["cells"] if c["label"] == t]
        if not cs:
            o.append(f"| [{t}] | *(no cell has its AUC effect at this tier; see T4 for [{t}] contrasts)* "
                     "| | | | | | | |")
            continue
        for c in cs:
            E = c["endpoints"]
            a, fn, dt = E["undisc_auc"], E["final_return"], E["det_final_return"]

            def tag(e):
                return "" if e["label"] == c["label"] else f" [{e['label']}]"
            r = c["instability"]["rate"]
            hol = f"; Holm p {c['holm']['p_holm']:.2g} ({c['holm']['family']})" if "holm" in c else ""
            if c["group"] == "x4":
                if c["x4"]["role"] == "sensitivity":
                    hol = f"; X4 sensitivity {c['x4']['test']}, unadjusted p {c['x4']['p_unadjusted']:.2g}"
                else:
                    hol = (f"; X4 {c['x4']['test']}, Holm p {c['holm']['p_holm']:.2g} (X4, size 3) → "
                           f"{', '.join(c['x4']['reading'])}")
                hol += "; **INTERIM**" if c.get("interim") else ""
            o.append(f"| [{t}] | `{c['id']}` ({short(c)}{hol}) | {c['eval_set']} | {c['n_pairs']} | "
                     f"{dci(a['paired']['mean'], a['paired']['t_ci'])} | {dci(a['pct']['mean'], a['pct']['t_ci'])} | "
                     f"{dci(fn['pct']['mean'], fn['pct']['t_ci'])}{tag(fn)} | "
                     f"{dci(dt['pct']['mean'], dt['pct']['t_ci'])}{tag(dt)} | "
                     f"{100 * r['off']['rate']:.1f} % / {100 * r['on']['rate']:.1f} %"
                     f"{tag(c['instability'])} |")
    o.append("")
    # T2
    o += ["## T2. Learning-rate tables (% of G_task)", "",
          "Arm score = 100·(mean − J_random)/G_task (± SE). Best-lr marks are within the 10-seed sweep only and carry "
          "their own label: only the Hopper arm-mean AUC over the four lr-pilot lrs (5e-4 to 4e-3) follows the "
          "pre-registered selection rule [P]; every other best-lr mark is [PH]. "
          "Large-n rows use other seed sets and the confirm eval; they are not comparable row-for-row with the sweep.",
          ""]
    for task in ("hopper", "lunar"):
        T = res["lr_tables"][task]
        o += [f"### {task} (G_task {T['G_task']:.1f}; sweep-row labels {T['labels']}; large-n rows: their own "
              f"label per row and effect; X4 rows: [{T.get('x4_rows_label', 'P')}])", "",
              "| lr | rows | n | AUC off / on | final off / on | det final off / on | unstable off / on | "
              "d AUC % [CI] | d final % [CI] | d det % [CI] | best in sweep |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]

        def arm2(r, k):
            parts = []
            for arm in ("off", "on"):
                v = r.get(f"{k}_{arm}")
                parts.append("–" if v is None else f"{v['norm_score']:.1f}±{v['norm_score_se']:.1f}")
            return " / ".join(parts)

        def un(r):
            parts = []
            for arm in ("off", "on"):
                v = r.get(f"unstable_{arm}")
                parts.append("–" if v is None else f"{v['n_unstable']}/{v['n']}")
            return " / ".join(parts)

        for r in T["sweep_rows"] + T["large_n_rows"] + T.get("x4_rows", []):
            dd = [dci(r[f"{k}_d_pct"]["mean"], r[f"{k}_d_pct"]["t_ci"]) if f"{k}_d_pct" in r else "–"
                  for k in ("undisc_auc", "final_return", "det_final_return")]
            kind = r["kind"]
            if r.get("x4"):
                kind = f"**{kind}**; {r['flag']}" + ("; **INTERIM**" if r.get("interim") else "")
            o.append(f"| {lr_tag(r['lr'])} | {kind} | {r['n_pairs']} | {arm2(r, 'undisc_auc')} | "
                     f"{arm2(r, 'final_return')} | {arm2(r, 'det_final_return')} | {un(r)} | {dd[0]} | {dd[1]} | "
                     f"{dd[2]} | {', '.join(r.get('best_marks', [])) or ''} |")
        o.append("")
        if T.get("x4_rows_note"):
            o += [T["x4_rows_note"], ""]
        if "frozen_selection" in T:
            F = T["frozen_selection"]
            parts = []
            for arm in ("off", "on"):
                fa = F["arms"][arm]
                parts.append(f"SC-{arm}: highest mean {lr_tag(fa['recomputed_best_lr'])}, tied "
                             f"{{{', '.join(lr_tag(x) for x in fa['recomputed_ties'])}}}, chosen lr*_{arm} = "
                             f"**{lr_tag(fa['recomputed_chosen_lr'])}**")
            o.append(f"**Frozen lr selection [P]** (`{F['source']}`; LR_DESIGN.md Stage L0: highest mean AUC over the "
                     "4-lr pilot grid 5e-4–4e-3; lrs with mean ≥ best − SE(best) are tied; the smallest tied lr is "
                     "chosen; recomputed here and identical to the frozen file): " + "; ".join(parts) + ". "
                     + F["note"])
            o.append("")
        o.append("Best lr per arm in the sweep (highest mean; lrs within 1 SE of the best; grid; label): " + "; ".join(
            f"{k}: {lr_tag(v['best_lr'])} ({', '.join(lr_tag(x) for x in v['within_1se_of_best'])}; "
            f"{'4-lr pilot grid' if len(v['grid']) == 4 else str(len(v['grid'])) + '-lr sweep'}; [{v['label']}])"
            for k, v in T["best_in_sweep"].items()))
        o.append("")
    # T3
    o += ["## T3. Speed versus final performance", "",
          "Sign of the 95 % paired-t CI: `+` excludes 0 above, `−` excludes 0 below, `0` contains 0. Each sign "
          "carries the label of its own endpoint: in confirmatory Stage 1 cells only the AUC is [C]; return at 50 %, "
          "final and det final are pre-registered CI-only secondaries [D] (no multiplicity control). The pattern "
          "column combines several unadjusted CIs by a rule introduced in this consolidation and is [PH] in every "
          "row.", "",
          "| cell | n | eval | AUC | return@50 % | final | det final | d% AUC / final / det | pattern [PH] |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s in res["speed_vs_final"]:
        dp, lb = s["d_pct"], s["labels"]
        o.append(f"| `{s['cell']}`{' **INTERIM**' if s.get('interim') else ''} | {s['n_pairs']} | {s['eval_set']} | "
                 f"{s['auc']} [{lb['auc']}] | "
                 f"{s['return_at_50pct']} [{lb['return_at_50pct']}] | {s['final']} [{lb['final']}] | "
                 f"{s['det_final']} [{lb['det_final']}] | "
                 f"{f1(dp['undisc_auc'])} / {f1(dp['final_return'])} / {f1(dp['det_final_return'])} | {s['pattern']} |")
    o.append("")
    # T4
    o += ["## T4. Contrasts", "",
          "| label | contrast | type | n | d [CI] raw | d % [CI] | note |", "|---|---|---|---|---|---|---|"]
    for t in TIERS:
        for c in [c for c in res["contrasts"] if c["label"] == t]:
            note = ""
            if "holm" in c:
                note = f"Holm p {c['holm']['p_holm']:.2g}"
            if c.get("uses_exploratory_cell"):
                note = "uses an exploratory (Z) cell (arm a failed G1); contrast pre-registered, CI only"
            if c["kind"] == "F2_excluded_interaction":
                note = "excluded from F2 (preregistration.json families.F2.excluded: Z cell exploratory); CI only"
            if c["kind"] == "welch_unpaired":
                ep = c["endpoints"]
                note = "; ".join(f"{k}: {dci(ep[k]['d_pct'], ep[k]['ci_pct'])} % [{ep[k]['label']}]"
                                 for k in ("final_return", "det_final_return"))
            if c["kind"] in ("x4_within_seed", "x4_welch_unpaired"):
                ep = c["endpoints"]
                note = "X4 descriptive (pre-registered, CI only); " + "; ".join(
                    f"{k}: {dci(ep[k]['d_pct'], ep[k]['ci_pct'])} % [{ep[k]['label']}]"
                    for k in ("final_return", "det_final_return") if k in ep)
                if c.get("interim"):
                    note = "**INTERIM**; " + note
            n = c["n"] if not isinstance(c["n"], list) else f"{c['n'][0]} vs {c['n'][1]}"
            o.append(f"| [{t}] | {c['id']} | {c['type']} | {n} | {dci(c['d'], c['ci'])} | "
                     f"{dci(c['d_pct'], c['ci_pct'])} | {note} |")
    o.append("")
    o += ["## Holm families", ""]
    for fname in ("F1", "F2", "F3"):
        h = res["holm_families"][fname]
        o.append(f"* **{fname}** [C] (size {h['holm_size']}; frozen size {h['holm_size_frozen']}; {h['endpoint']}): "
                 + "; ".join(f"`{m}`" for m in h["members"])
                 + ("" if not h.get("excluded") else
                    ". Excluded [E]: " + "; ".join(f"`{x['id']}` ({x['excluded_because']})" for x in h["excluded"])))
    hx = X["holm_family"]
    o.append(f"* **X4** [P] (size {hx['holm_size']}, fixed; {hx['endpoint']}; {hx['rule']}): "
             + "; ".join(f"`{m}` p {pfmt(hx['p_raw'][m])} → Holm {pfmt(hx['p_holm'][m])}"
                         for m in hx["members"]) + ("  **INTERIM**" if X["interim"] else ""))
    o.append("")
    o += x4_md(res)
    o += ["## Label notes", ""] + [f"* {n}" for n in res["label_notes"]] + [""]
    o += ["## Differences from the prior write-up (SC_CONCLUSIONS.md, not edited)", ""]
    o += [f"* {n['where']}: says '{n['prior_text']}'; here {n['consolidated']}. {n['note']}"
          for n in res["prior_writeup_notes"]] + [""]
    cs = res["crosscheck_summary"]
    o += ["## Cross-check", "",
          f"{cs['n_compared']} stored quantities compared against the recomputation ({cs['tolerance']}); "
          f"{cs['n_mismatch']} mismatches, {cs['n_unexplained']} unexplained.", "",
          "| source | compared | mismatches | max abs diff |", "|---|---|---|---|"]
    for s, b in cs["by_source"].items():
        o.append(f"| {s} | {b['compared']} | {b['mismatch']} | {b['max_abs_diff']:.2g} |")
    for m in res["crosscheck_mismatches"]:
        o.append(f"* `{m['source']}:{m['path']}` stored {m['stored']} vs {m['recomputed']}: {m['explanation']}")
    o.append("")
    xs = X["crosscheck_summary"]
    if not xs["present"]:
        o += [f"**X4 cross-check:** not run: `{xs['file']}` does not exist. {xs.get('note', '')}", ""]
    else:
        o += [f"**X4 cross-check** against `{xs['file']}` (frozen analyze_x4.py output; stored interim "
              f"{xs['stored_interim']}; stale {xs['stale']}): {xs['n_compared']} quantities compared, "
              f"{xs['n_mismatch']} mismatches, {xs['n_skipped']} skipped (different seed sets when the stored file "
              "was made from another set of terminal runs).", ""]
        for m in res["x4_crosscheck_mismatches"][:30]:
            o.append(f"* MISMATCH `{m['path']}` stored {m['stored']} vs {m['recomputed']}")
        for sk in xs["skipped"][:12]:
            o.append(f"* skipped `{sk['path']}`: {sk['reason']}")
        if len(xs["skipped"]) > 12:
            o.append(f"* ... {len(xs['skipped']) - 12} more skipped entries (control_cells.json x4.crosscheck_summary)")
        o.append("")
    return "\n".join(o)


def x4_md(res: dict) -> list[str]:
    X = res["x4"]
    rs = X["run_status"]
    tag = " — INTERIM" if X["interim"] else ""
    o = [f"## X4: pre-registered follow-up [P], readings{tag}", "",
         "Design `configs/next_phase_x4/X4_DESIGN.md` (frozen with `x4_manifest.json` before the first run); seeds "
         "1000–1039, confirm eval, n = 40 per arm; arms L-off-1e-3, L-off-2e-3, L-off-4e-3, L-on-4e-3 (Lunar L16 "
         "c1 N), H-off-2e-3, H-on-2e-3 (Hopper L4 c1 N K16). Readings below are computed mechanically from the "
         "numbers in this file by the design's rules.", ""]
    if X["interim"]:
        o += [f"**INTERIM** ({rs['complete']} complete, {rs['failed_terminal']} failed, {rs['pending']} not terminal "
              "of 240): readings are interim looks, descriptive only, not results.", ""]
    o += ["| arm | complete | failed | not terminal | audit-excluded | AUC arm score | final | det final | unstable |",
          "|---|---|---|---|---|---|---|---|---|"]
    for arm, A in X["arms"].items():
        e = A["endpoints"]

        def sc(k):
            v = e[k]
            return "–" if v["n"] < 2 else f"{v['norm_score']:.1f} ± {v['norm_score_se']:.1f}"
        u = A["instability"]
        o.append(f"| {arm} | {A['complete_valid']}/{A['planned']} | {len(A['failed_terminal'])} | "
                 f"{len(A['pending'])} | {len(A['audit_invalid'])} | {sc('undisc_auc')} | {sc('final_return')} | "
                 f"{sc('det_final_return')} | {u['n_unstable']}/{u['n']} |")
    o += ["", "Arm scores: 100·(mean − J_random)/G_task ± SE, every complete audit-valid run of the arm [P, "
          "descriptive].", "",
          "| test | contrast | n | AUC d [95 % t CI] | AUC d % [CI] | p (raw) | Holm p (X4) | reading |",
          "|---|---|---|---|---|---|---|---|"]
    for t, e in X["tests"].items():
        if not e["evaluable"]:
            o.append(f"| {t} [P] | {e['description']} | – | – | – | – | "
                     f"{pfmt(e.get('p_holm')) if 'p_holm' in e else '–'} | not evaluable |")
            continue
        p = pfmt(e["p_raw"]) if "p_raw" in e else f"{pfmt(e['p_unadjusted'])} (unadjusted)"
        ph = pfmt(e["p_holm"]) if "p_holm" in e else "outside the family"
        o.append(f"| {t} [P] | {e['description']} | {e['n_pairs']} | {dci(e['d'], e['t_ci'])} | "
                 f"{dci(e['d_pct'], e['ci_pct'])} | {p} | {ph} | {', '.join(e['reading'])} |")
    o += ["", f"Rules: {X['readings_rule']}. Margins δ: Lunar {X['tests']['H1']['delta']:.2f}, Hopper "
          f"{X['tests']['H3']['delta']:.2f}.", "",
          "**Allowed wording (X4_DESIGN.md), selected mechanically:**", ""]
    for w in X["allowed_wording"]:
        cav = f" — caveat: {w['caveat']}" if w.get("caveat") else ""
        lab = (f"[{w['label']} contrasts; verdict threshold {w['verdict_label']}]" if w.get("verdict_label")
               else f"[{w['label']}]")
        o.append(f"* {lab} {w['from']}: \"{w['wording']}\"{cav}{' (INTERIM)' if X['interim'] else ''}")
    if not X["allowed_wording"]:
        o.append("* none")
    for w in X["readings_without_wording"]:
        o.append(f"* {w['from']}: reading {', '.join(w['reading'])}: the design allows no wording for it")
    def alts(a):
        return "; ".join(f"{k.replace(' (used)', '')} {v}" for k, v in a.items() if "(used)" not in k)

    o += ["", "**Does SC's advantage grow with the step size?** ([D] contrasts; verdict threshold [PH]: 'positive' "
          "= 95 % CI above 0 is operationalised in this consolidation, not in X4_DESIGN.md; needs H2 and H3 both "
          "'benefit' and both lr × SC Welch contrasts positive)", ""]
    for task, g in X["grows_with_step_size"].items():
        al = alts(g.get("alternative_thresholds") or {})
        o.append(f"* {TASKNAME[task]}: `{g['contrast']}` d % {dci(g['d_pct'], g['ci_pct']) if g['d'] is not None else '–'}"
                 f" → CI above 0: **{g['status']}** [verdict PH]" + (f" (alternative: {al})" if al else ""))
    o += ["", "**'Usable step-size range' conditions** (not a tested claim; conditions 1-2 use [D] contrasts with "
          "verdict thresholds [PH] introduced in this consolidation ('worse' = CI below 0, 'not worse' = CI lower "
          "bound above −δ); condition 3 is the design's 'benefit' reading [P]; all three must be met for the wording "
          "to be allowed descriptively, and the wording then carries '[D] contrasts; verdict threshold [PH]'):", ""]
    for task, u in X["usable_range"].items():
        o.append(f"* **{TASKNAME[task]}: {u['status'].upper()}** [verdict threshold {u.get('verdict_label', 'PH')}]"
                 + (" — wording allowed descriptively: " f"\"{u['wording']}\"" if u["all_met"] else ""))
        for c in u["conditions"]:
            val = ""
            if c.get("d") is not None:
                val = f"; d {dci(c['d'], c['ci'])} (d % {dci(c.get('d_pct'), c.get('ci_pct') or [None, None])})"
            if c.get("reading"):
                val = f"; reading {', '.join(c['reading'])}"
            al = alts(c.get("alternative_thresholds") or {})
            o.append(f"  * {c['condition']}. {c['text']} [{c['basis']}]: **{c['status']}** "
                     f"[verdict {c.get('verdict_label', 'PH')}]{val}" + (f"; alternative thresholds: {al}" if al else ""))
        m = u.get("condition1_magnitude")
        if m:
            o.append(f"  * Size of condition 1: {m['text']}.")
        for k in u.get("context", []):
            if not k["evaluable"]:
                o.append(f"  * Context (not a condition): {k['text']}: not evaluable yet")
                continue
            ep = k["endpoints_pct"]
            fin = ", ".join(f"{lab} {dci(ep[x]['d_pct'], ep[x]['ci_pct'])}" for x, lab in
                            (("final_return", "final"), ("det_final_return", "det final")) if x in ep)
            o.append(f"  * Context (not a condition) [D]: {k['text']}: AUC d {dci(k['d'], k['ci'])} (d % "
                     f"{dci(k['d_pct'], k['ci_pct'])})" + (f"; {fin} (% of gap)" if fin else ""))
    o += ["", f"Operationalisation: {X['operationalisation']}", ""]
    if X["not_evaluable"]:
        o += ["Not evaluable yet: " + "; ".join(f"`{x['id']}` ({x['reason']})" for x in X["not_evaluable"]), ""]
    au = res["audit"]["x4"]
    o += [f"X4 run audit: {au['checked']} runs with a manifest checked against `{au['frozen_manifest']}` (code hash "
          f"{au['expected_code_hash']}; recorded and recomputed config hash); {au['n_invalid']} excluded; frozen-file "
          f"integrity: manifest sha256 {au['manifest_sha256_matches']}, design {au['design_sha256_matches']}, "
          f"analyze_x4.py {au['analysis_sha256_matches']}, analysis libs "
          f"{all(au['analysis_libs_match'].values())}.", ""]
    return o


# ------------------------------------------------------------------------------------------------------ figure
def forest(res: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from matplotlib.transforms import blended_transform_factory

    plt.rcParams.update({"font.family": "serif", "font.size": 9})
    cells = [c for c in res["cells"] if c["group"] in ("stage1", "lr_confirm", "x1", "x3a", "x4")]
    keys = (("undisc_auc", "AUC"), ("final_return", "final (stochastic)"), ("det_final_return", "final (deterministic)"))
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 0.22 * len(cells) + 1.1), sharey=True)
    y = np.arange(len(cells))[::-1]
    for ax, (k, title) in zip(axs, keys):
        # evidence label of THIS panel's endpoint, per row, in a column at the panel's right edge
        tr = blended_transform_factory(ax.transAxes, ax.transData)
        for yi, c in zip(y, cells):
            e = c["endpoints"][k]["pct"]
            col = "#0072B2" if e["t_ci"][0] > 0 else "#D55E00" if e["t_ci"][1] < 0 else "#777777"
            ax.plot(e["t_ci"], [yi, yi], color=col, lw=1.2)
            ax.plot([e["mean"]], [yi], "o", color=col, ms=3)
            ax.text(1.02, yi, f"[{c['endpoints'][k]['label']}]", transform=tr, ha="left", va="center", fontsize=6.5,
                    color="#333333", clip_on=False)
        ax.axvline(0, color="#777777", lw=0.6)
        ax.grid(axis="x", color="#dddddd", lw=0.6)
        ax.set_title(title)
    fig.supxlabel("SC-on − SC-off, % of the PPO − random gap G_task (95 % paired-t CI; blue/orange: CI excludes 0).\n"
                  "Bracket right of each panel: evidence label of THAT panel's endpoint (Stage 1 finals are [D]).",
                  fontsize=7.5)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([c["id"].split(".", 1)[1] for c in cells], fontsize=7)
    if res["x4"]["interim"]:
        fig.text(0.995, 0.995, "X4 rows: INTERIM", ha="right", va="top", fontsize=8, color="#D55E00",
                 fontweight="bold")
    fig.tight_layout(w_pad=2.2)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"control_forest.{ext}", dpi=200, metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
