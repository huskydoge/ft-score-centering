"""NP conditional lr follow-up (configs/next_phase_lr/LR_DESIGN.md): does SC's Hopper benefit survive per-arm lr tuning?

Roots: configs/next_phase_lr and results/next_phase_lr (own executor lock, ledger and budget), so the follow-up can
run while NP Stage 1 runs into results/next_phase.  Every training run goes through the follow-up executor
(sc_rl.followup.schedule.execute) and the NP child runner (sc_rl.next_phase.runner: training-code hash check, then
the follow-up runner: frozen-manifest config check, run lock, trainer).

matrix  experiment_matrix.yaml is generated once (`run_lr.py init`, build_matrix) from configs/next_phase/
        experiment_matrix.yaml: defaults / tasks / methods / resources / eval seeds unchanged, so the recipe is
        Stage 1 np_B (1, N); budget blocks {pilot_stress, np_lr, reserve}; seeds lr_pilot and np_lr added; the
        next_phase section dropped and an lr_followup section added (grid, recipe, selection rule, analysis).
recipe  Hopper-v5, tis_gae (SC-off) / tis_gae_sc (SC-on), L4, run overrides {tis_cap: 1.0, aux_k: 16, actor_lr: lr}
        (critic level N: no overrides).  stage1_identity() checks that the confirm SC-off / SC-on run at lr 1e-3
        resolves to exactly the config (hash) of Stage 1's fu.np_B.hopper.<method>.L4.c1.N.K16.s<seed>.
pilot   Stage L0: grid x {off, on} x seeds 0-9, block and budget block pilot_stress (tuning eval seeds), full
        nominal length, pilot eval.  Run ids fu.pilot_stress.hopper.<method>.L4.c1.N.K16.lr<lr>.s<seed>.
        pilot_matrix_check(): before any launch, the Stage 1 identity and regeneration_diff() (the matrix is
        exactly build_matrix() of the NP matrix, i.e. not edited after init) must hold.
select  per arm: mean / SD / SE / n of the undiscounted AUC (failed or non-finite run = J_random, counted);
        lr* = best mean unless smaller lrs are within one SE of the best mean (the best lr's SE): smallest tied lr.
        -> configs/next_phase_lr/selection.json.  Refuses unless every pilot is terminal (complete or
        numerical_failure) on the frozen training code with its planned config.
freeze  preregistration.json + run_manifest.json (+ .sha256; byte copies of LR_DESIGN.md, the matrix, the
        resolutions and selection.json in frozen_inputs/); the selection is recomputed and must equal selection.json.
confirm Stage L1: seeds 500-699, block np_lr, confirmatory eval seeds; per seed SC-off at lr*_off then SC-on at
        lr*_on, adjacent.  The executor's pair_key includes the run overrides, so two arms at different lrs would
        not be admitted as a pair; lr_pairing() makes np_lr pairs key on the overrides without actor_lr for the
        duration of the confirm executor call, so both runs of a seed are admitted atomically.
analyze complete pairs only: d = AUC(on) - AUC(off); MC sign-flip, paired-t and bootstrap CIs, worst-rank
        sensitivity, failure counts, secondary endpoints (Stage 1 definitions), the mechanical reading (with F1's
        Hopper large-effect rule, CI within +-2 delta, in the replication case), the pilot table and per-lr mean
        pilot curves (descriptive).  All parameters from the preregistration.

The files that compute the selection and the L1 numbers are hashed at freeze (ANALYSIS_CODE).
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from ..followup import schedule as SCH
from ..followup.analysis import curve, load, summarize as run_summary
from ..followup.config import ROOT, TUNING_PHASES, FURunSpec, followup_code_hash, load_matrix, resolve_config
from ..followup.schedule import PAIRED_BLOCKS, Planned, budget_state, plan_run, status
from ..utils import canonical_json, read_json, sha256_file, sha256_obj, to_jsonable, version_info, write_json
from . import stats as ST

CONFIGS = ROOT / "configs" / "next_phase_lr"
RESULTS = ROOT / "results" / "next_phase_lr"
NP_CONFIGS = ROOT / "configs" / "next_phase"
NP_RESULTS = ROOT / "results" / "next_phase"
NP_MATRIX = NP_CONFIGS / "experiment_matrix.yaml"
NP_RESOLUTIONS = NP_CONFIGS / "pilot_resolutions.json"
NP_PREREG = NP_CONFIGS / "preregistration.json"
PILOT_BLOCK = "pilot_stress"
CONFIRM_BLOCK = "np_lr"
# Terminal run states, defined here (as in sc_rl.next_phase.analyze) rather than taken from sc_rl.followup.schedule:
# they decide the failure counts, the worst-rank sensitivity set and the interim label, so they must live in a file
# hashed at freeze (ANALYSIS_CODE).  tests/next_phase/test_lr_followup.py checks they equal the executor's.
TERMINAL = ("complete", "numerical_failure", "error", "budget_censored")
SELECTABLE = ("complete", "numerical_failure")
SECONDARY = ("disc_auc", "final_return", "return_at_50pct", "det_final_return")
FROZEN_COPIES = "frozen_inputs"
PKG = Path(__file__).resolve().parents[1]
# code that computes the selection table and the L1 numbers: this file (including TERMINAL), its statistics (and
# what they call), the run-file readers.  scripts/next_phase/run_lr.py only dispatches.
ANALYSIS_CODE = ("next_phase/lr_followup.py", "next_phase/stats.py", "analysis.py", "followup/analysis.py")
# config keys that may differ between an lr pilot (tuning eval seeds, pilot eval) and a Stage 1 run at the same seed
PILOT_EVAL_KEYS = ("eval", "tuning_eval_seeds", "eval_env_seeds", "final_eval_env_seeds", "det_eval_env_seeds")

SELECTION_RULE = ("per arm: lr* is the lr with the highest mean undiscounted AUC over the pilot seeds; any lr whose "
                  "mean is within one seed-SE (the SE of the best lr's mean) of the best counts as tied (mean >= best "
                  "mean - SE(best)); among tied lrs the smallest is chosen; a failed or non-finite pilot run counts as "
                  "AUC = J_random for this rule, and the count is reported")
READINGS = [
    "d > 0 with p < alpha: SC's Hopper benefit survives per-arm lr tuning",
    "95 % paired-t CI within +-delta: the benefit is equivalent to what lr tuning gives SC-off (SC is not needed "
    "when lr is tuned)",
    "d < 0 with p < alpha: harm after tuning",
    "otherwise: inconclusive",
    "lr*_off = lr*_on = 1e-3: L1 is a replication of F1 on new seeds and is read as such, i.e. also with F1's "
    "Hopper large-effect rule (configs/next_phase/DESIGN.md section 5): large effect excluded iff the 95 % paired-t "
    "CI lies within +-large = +-2 delta = +-113.0",
    "the pilot selection table is reported in full; its per-lr curves are descriptive only",
]


@dataclass(frozen=True)
class LRRoots:
    configs: Path = CONFIGS
    results: Path = RESULTS

    @property
    def matrix(self) -> Path:
        return self.configs / "experiment_matrix.yaml"

    @property
    def design(self) -> Path:
        return self.configs / "LR_DESIGN.md"

    @property
    def resolutions(self) -> Path:
        return self.configs / "pilot_resolutions.json"

    @property
    def selection(self) -> Path:
        return self.configs / "selection.json"

    @property
    def prereg(self) -> Path:
        return self.configs / "preregistration.json"

    @property
    def manifest(self) -> Path:
        return self.configs / "run_manifest.json"

    @property
    def copies(self) -> Path:
        return self.configs / FROZEN_COPIES


def is_frozen(roots: LRRoots) -> bool:
    return roots.prereg.exists() or roots.manifest.exists()


def _norm(x):
    """JSON-normal form (what a write_json / read_json round trip gives), for comparisons."""
    return json.loads(canonical_json(to_jsonable(x)))


# ----------------------------------------------------------------------------
# matrix
# ----------------------------------------------------------------------------


def lr_tag(lr: float) -> str:
    """5e-4, 1e-3, 2.5e-3: shortest mantissa, exponent without padding; round-trips to the same float."""
    m, e = f"{float(lr):.12e}".split("e")
    m = m.rstrip("0").rstrip(".")
    t = f"{m}e{int(e)}"
    if float(t) != float(lr):
        raise ValueError(f"lr {lr!r} has no exact short tag")
    return t


def run_tag(L: dict, lr: float) -> str:
    return f"c{float(L['tis_cap']):g}.{L['critic_level']}.K{int(L['aux_k'])}.lr{lr_tag(lr)}"


def build_matrix(src: dict, src_path: Path = NP_MATRIX, np_prereg: dict | None = None) -> dict:
    """The lr follow-up matrix from the NP matrix (LR_DESIGN.md): see the module docstring."""
    M = copy.deepcopy(src)
    np_ = M.pop("next_phase")
    ref = np_["reference"]["hopper"]
    J, delta = float(ref["J_random"]), float(ref["delta"])
    if (J, delta) != (15.530130371003093, 56.50957265626965):
        raise ValueError(f"NP hopper reference changed: J_random {J}, delta {delta}")
    if int(np_["lags"]["hopper"]) != 4:
        raise ValueError("NP hopper lag is not 4")
    pre = np_prereg if np_prereg is not None else read_json(NP_PREREG)
    k = pre["K"]["hopper.tis_gae.L4.c1.N"]
    if int(k["K"]) != 16 or k.get("flagged"):
        raise ValueError(f"NP frozen K of hopper.tis_gae.L4.c1.N is {k}, LR_DESIGN.md says 16")
    if np_["critic_levels"]["N"] != {}:
        raise ValueError("NP critic level N has overrides")
    eqv = np_["equivalence"]["hopper"]
    large = float(eqv["large"])
    if float(eqv["equiv"]) != delta or large != 2 * delta:
        raise ValueError(f"NP hopper equivalence margins {eqv} are not (delta, 2 delta)")
    if pre["endpoints"]["equivalence"]["hopper"] != {"equiv": delta, "large": large}:
        raise ValueError("NP preregistration hopper equivalence margins differ from the NP matrix")
    M["study"] = "score_centering_next_phase_lr"
    blocks = {PILOT_BLOCK: 170_000_000, CONFIRM_BLOCK: 850_000_000, "reserve": 100_000_000}
    b = M["budget"]
    b["blocks"] = blocks
    b["train_transitions"] = sum(blocks.values())          # 1.12e9: the blocks plus the overshoot reserve
    b["eval_transitions"] = 200_000_000                     # worst case 80 x 135k (pilot eval) + 400 x 340k = 146.8M
    b.pop("diag_transitions", None)
    M["seeds"]["lr_pilot"] = {"start": 0, "n": 10}
    M["seeds"]["np_lr"] = {"start": 500, "n": 200}
    rel = lambda p: str(Path(p).resolve().relative_to(ROOT)) if Path(p).resolve().is_relative_to(ROOT) else str(p)  # noqa: E731
    M["lr_followup"] = {
        "design": "LR_DESIGN.md",
        "trigger": "NP Stage 1 F1 hopper.tis_gae.L4.c1.N (results/next_phase/analysis/interim_F1_0333.json): n = 200, "
                   "mean d = +95.95, 95 % t-CI [66.1, 125.8], Holm p = 2e-6",
        "training_code_hash": pre["code_hash"],
        "task": "hopper", "algo": "tis_gae", "methods": {"off": "tis_gae", "on": "tis_gae_sc"},
        "lag": 4, "tis_cap": 1.0, "critic_level": "N", "critic_overrides": {}, "aux_k": 16,
        "lr_grid": [5e-4, 1e-3, 2e-3, 4e-3], "stage1_lr": 1e-3,
        "pilot": {"block": PILOT_BLOCK, "budget_block": PILOT_BLOCK, "seeds": "lr_pilot",
                  "eval": "pilot.pilot_eval", "length": "full nominal (tasks.hopper.nominal_steps)"},
        "confirm": {"block": CONFIRM_BLOCK, "budget_block": CONFIRM_BLOCK, "seeds": "np_lr",
                    "eval": "tasks.hopper.eval (confirmatory eval seeds)"},
        "reference": {"J_random": J, "delta": delta},
        "selection": {"rule": SELECTION_RULE, "per_arm": True, "failure_value": "J_random"},
        "analysis": {"endpoint": "undisc_auc",
                     "effect": "per seed d = AUC(SC-on, lr*_on) - AUC(SC-off, lr*_off), complete pairs only",
                     "signflip": {"flips": 1000000, "seed": 12345, "two_sided": True}, "alpha": 0.05,
                     "ci_level": 0.95, "bootstrap": {"resamples": 20000, "seed": 0}, "equivalence_margin": delta,
                     "large_effect_margin": large,
                     "large_effect_role": "F1's Hopper large-effect exclusion (CI within +-large); reported "
                                          "always, part of the reading only when lr*_off = lr*_on = stage1_lr "
                                          "(replication of F1)",
                     "family": "single test in its own family",
                     "secondary": list(SECONDARY) + ["unstable"]},
        "readings": list(READINGS),
        "stage1_reference": {"matrix": "configs/next_phase/experiment_matrix.yaml",
                             "resolutions": "configs/next_phase/pilot_resolutions.json",
                             "manifest": "configs/next_phase/run_manifest.json",
                             "results": "results/next_phase", "cell": "hopper.tis_gae.L4.c1.N"},
        "source_matrix": {"path": rel(src_path), "sha256": sha256_file(src_path)},
    }
    return M


HEADER = """\
# NP conditional lr follow-up (configs/next_phase_lr/LR_DESIGN.md). GENERATED ONCE by `scripts/next_phase/run_lr.py
# init` (sc_rl.next_phase.lr_followup.build_matrix) from configs/next_phase/experiment_matrix.yaml: defaults, tasks,
# methods, resources and the eval-seed bases are unchanged, so every run resolves to the Stage 1 np_B (1, N) recipe
# with actor_lr as the only varied factor. Budget blocks: pilot_stress, np_lr, reserve. Seeds lr_pilot / np_lr added.
# The next_phase section is dropped; the follow-up is described under `lr_followup:`. Do not edit (frozen input).
"""


def matrix_text(M: dict) -> str:
    text = HEADER + yaml.safe_dump(M, sort_keys=False, default_flow_style=None, width=120)
    if yaml.safe_load(text) != M:
        raise ValueError("generated matrix does not round-trip through YAML")
    return text


def init(roots: LRRoots, source_matrix: Path = NP_MATRIX, source_resolutions: Path = NP_RESOLUTIONS,
         log=print) -> int:
    """Write <configs>/experiment_matrix.yaml once (refuses if it exists) and copy pilot_resolutions.json."""
    if roots.matrix.exists():
        log(f"[refuse] {roots.matrix} exists: the matrix is generated once")
        return 2
    if roots.resolutions.exists() and roots.resolutions.read_bytes() != Path(source_resolutions).read_bytes():
        log(f"[refuse] {roots.resolutions} exists and differs from {source_resolutions}")
        return 2
    M = build_matrix(load_matrix(source_matrix), Path(source_matrix))
    text = matrix_text(M)
    roots.configs.mkdir(parents=True, exist_ok=True)
    roots.matrix.write_text(text)
    if not roots.resolutions.exists():
        shutil.copyfile(source_resolutions, roots.resolutions)
    load_lr_matrix(roots.matrix)
    log(f"wrote {roots.matrix} (sha256 {sha256_file(roots.matrix)[:16]}) and {roots.resolutions}")
    return 0


def expand_seeds(spec) -> list[int]:
    if isinstance(spec, dict):
        return list(range(int(spec["start"]), int(spec["start"]) + int(spec["n"])))
    if isinstance(spec, (list, tuple)):
        return [int(s) for s in spec]
    return [int(spec)]


def seeds_of(M: dict, name: str) -> list[int]:
    return expand_seeds(M["seeds"][name])


def load_lr_matrix(path) -> dict:
    """The follow-up loader plus the lr follow-up contract."""
    M = load_matrix(path)
    L = M.get("lr_followup")
    if not L:
        raise ValueError("matrix has no lr_followup section")
    for k in ("training_code_hash", "task", "algo", "methods", "lag", "tis_cap", "critic_level", "critic_overrides",
              "aux_k", "lr_grid", "stage1_lr", "pilot", "confirm", "reference", "selection", "analysis", "readings",
              "stage1_reference"):
        if k not in L:
            raise ValueError(f"lr_followup missing {k!r}")
    g = [float(x) for x in L["lr_grid"]]
    if g != sorted(set(g)) or min(g) <= 0 or float(L["stage1_lr"]) not in g:
        raise ValueError(f"lr_grid {g} must be increasing, positive and contain stage1_lr")
    for lr in g:
        lr_tag(lr)
    off, on = M["methods"][L["methods"]["off"]], M["methods"][L["methods"]["on"]]
    if off.get("sc") or not on.get("sc") or off["algo"] != on["algo"] or off["algo"] != L["algo"]:
        raise ValueError("lr_followup.methods: off must be SC-off and on SC-on of lr_followup.algo")
    pb, cb = L["pilot"]["block"], L["confirm"]["block"]
    if pb not in TUNING_PHASES or cb in TUNING_PHASES or cb not in PAIRED_BLOCKS:
        raise ValueError("pilot block must use tuning eval seeds, the confirm block confirmatory ones (and be paired)")
    for blk in (L["pilot"]["budget_block"], L["confirm"]["budget_block"], "reserve"):
        if blk not in M["budget"]["blocks"]:
            raise ValueError(f"budget block {blk!r} missing")
    A = L["analysis"]
    if not A["signflip"]["two_sided"] or int(A["bootstrap"]["seed"]) != 0 \
            or abs(float(A["alpha"]) - (1 - float(A["ci_level"]))) > 1e-12:
        raise ValueError("lr_followup.analysis: the sign-flip test is two-sided, the bootstrap seed is 0 "
                         "(sc_rl.next_phase.stats.summarize) and alpha = 1 - ci_level")
    if not float(A["large_effect_margin"]) > float(A["equivalence_margin"]) > 0:
        raise ValueError("lr_followup.analysis: need large_effect_margin > equivalence_margin > 0")
    conf = set(seeds_of(M, L["confirm"]["seeds"]))
    for name, spec in M["seeds"].items():
        if name in (L["confirm"]["seeds"],) or not isinstance(spec, (dict, list)):
            continue
        if conf & set(expand_seeds(spec)):
            raise ValueError(f"confirm seeds overlap seeds.{name}")
    return M


def methods(M: dict) -> dict:
    return dict(M["lr_followup"]["methods"])


def recipe_overrides(M: dict, lr: float, pilot: bool) -> dict:
    L = M["lr_followup"]
    ov = copy.deepcopy(L["critic_overrides"])
    ov.update({"tis_cap": float(L["tis_cap"]), "aux_k": int(L["aux_k"]), "actor_lr": float(lr)})
    if pilot:
        ov["eval"] = copy.deepcopy(M["pilot"]["pilot_eval"])
    return ov


# ----------------------------------------------------------------------------
# plans
# ----------------------------------------------------------------------------


def plan_one(M: dict, res: dict, arm: str, lr: float, seed: int, pilot: bool) -> Planned:
    L = M["lr_followup"]
    st = L["pilot"] if pilot else L["confirm"]
    task = L["task"]
    nominal = int(M["tasks"][task]["nominal_steps"]) if pilot else None
    r = plan_run(M, res, st["block"], st["budget_block"], task, L["methods"][arm], int(seed), int(L["lag"]), 0,
                 nominal=nominal, overrides=recipe_overrides(M, lr, pilot), tag=run_tag(L, lr),
                 eval_len=res.get("eval_len"))
    if r.skip_reason:
        raise ValueError(f"{r.spec.run_id}: {r.skip_reason}")
    r.extra = {"kind": "pilot" if pilot else "confirm", "arm": arm, "lr": float(lr), "seed": int(seed),
               "method": L["methods"][arm]}
    return r


def pilot_plan(M: dict, res: dict) -> list[Planned]:
    """grid x {off, on} x pilot seeds, ordered by (seed, lr, arm) so every lr / arm progresses together."""
    L = M["lr_followup"]
    seeds = seeds_of(M, L["pilot"]["seeds"])
    runs = [plan_one(M, res, arm, lr, s, True) for s in seeds for lr in L["lr_grid"] for arm in ("off", "on")]
    if len({r.spec.run_id for r in runs}) != len(runs):
        raise ValueError("duplicate pilot run ids")
    return runs


def confirm_plan(M: dict, res: dict, lr_off: float, lr_on: float) -> list[Planned]:
    """Per confirm seed: SC-off at lr*_off, then SC-on at lr*_on (adjacent)."""
    L = M["lr_followup"]
    runs = []
    for s in seeds_of(M, L["confirm"]["seeds"]):
        runs.append(plan_one(M, res, "off", lr_off, s, False))
        runs.append(plan_one(M, res, "on", lr_on, s, False))
    if len({r.spec.run_id for r in runs}) != len(runs):
        raise ValueError("duplicate confirm run ids")
    return runs


def lr_pair_key(r: Planned, base=None):
    """The executor's pair key, except that an np_lr run keys on its overrides without actor_lr: the two arms of a
    seed differ only in method and (possibly) actor_lr, and are admitted together."""
    base = base or SCH.pair_key
    k = base(r)
    if k[0] == "single" or r.spec.block != CONFIRM_BLOCK:
        return k
    ov = {kk: v for kk, v in r.spec.overrides.items() if kk != "actor_lr"}
    return (r.spec.block, r.spec.task, r.spec.seed, r.spec.lag, json.dumps(ov, sort_keys=True))


@contextlib.contextmanager
def lr_pairing():
    """While active, sc_rl.followup.schedule.execute groups the np_lr arms of a seed into one atomically admitted
    pair (execute looks pair_key up in its module globals at call time).  Restored on exit."""
    orig = SCH.pair_key
    key = lambda r: lr_pair_key(r, orig)  # noqa: E731
    SCH.pair_key = key
    try:
        if SCH.execute.__globals__.get("pair_key") is not key:
            raise RuntimeError("execute does not resolve pair_key from sc_rl.followup.schedule")
        yield key
    finally:
        SCH.pair_key = orig


def groups_of(runs: list[Planned], key) -> list[list[Planned]]:
    """The executor's grouping of consecutive runs (schedule.execute)."""
    out: list[list[Planned]] = []
    for r in runs:
        if out and key(out[-1][0]) == key(r) and key(r)[0] != "single":
            out[-1].append(r)
        else:
            out.append([r])
    return out


def manifest_row(r: Planned) -> dict:
    return {**r.to_dict(), "lr": dict(r.extra)}


def planned_from_row(row: dict) -> Planned:
    p = Planned(FURunSpec(**row["spec"]), row["budget_block"], row["priority"], row["nominal_steps"],
                row["max_batch"], row["expected_eval_transitions"], row["config_hash"],
                worst_eval=int(row.get("worst_eval_transitions", 0)))
    p.extra = dict(row.get("lr", {}))
    return p


# ----------------------------------------------------------------------------
# recipe identity with Stage 1 np_B (1, N)
# ----------------------------------------------------------------------------


def config_diff(a: dict, b: dict) -> dict:
    """{key: {"stage1": a[key], "lr": b[key]}} for top-level keys whose values differ."""
    keys = sorted(set(a) | set(b))
    return {k: {"stage1": a.get(k), "lr": b.get(k)} for k in keys
            if canonical_json(to_jsonable(a.get(k))) != canonical_json(to_jsonable(b.get(k)))}


def stage1_identity(M: dict, res: dict) -> dict:
    """Does the lr follow-up run the Stage 1 np_B (1, N) recipe?  Checks, per arm:

    * the Stage 1 config recomputed from the NP matrix + resolutions reproduces the frozen NP manifest's config hash
      (and the recorded config hash of that run, if it has a manifest under results/next_phase);
    * the confirm run at lr = stage1_lr at that Stage 1 seed hashes to the frozen Stage 1 config (no key differs),
      and at the first and last confirm seed it equals the Stage 1 recipe re-planned at that seed;
    * every other grid lr differs in actor_lr only; the lr pilot at stage1_lr differs in the eval keys only
      (tuning eval seeds, pilot eval)."""
    L = M["lr_followup"]
    ref = L["stage1_reference"]
    npM = load_matrix(ROOT / ref["matrix"])
    npres = read_json(ROOT / ref["resolutions"])
    rows = [r for r in read_json(ROOT / ref["manifest"])["runs"] if r.get("np", {}).get("cell") == ref["cell"]]
    conf = seeds_of(M, L["confirm"]["seeds"])
    lr0 = float(L["stage1_lr"])
    out: dict = {"ok": True, "cell": ref["cell"], "stage1_lr": lr0, "arms": {}, "problems": []}

    def bad(msg):
        out["ok"] = False
        out["problems"].append(msg)

    for arm, method in methods(M).items():
        ar = sorted((r for r in rows if r["np"]["arm"] == arm and r["spec"]["method"] == method),
                    key=lambda r: r["spec"]["seed"])
        if not ar:
            bad(f"{arm}: no Stage 1 rows of {ref['cell']}")
            continue
        ovs = {json.dumps(r["spec"]["overrides"], sort_keys=True) for r in ar}
        if len(ovs) != 1:
            bad(f"{arm}: Stage 1 rows of {ref['cell']} do not share one override set")
        r0 = ar[0]
        s0 = int(r0["spec"]["seed"])
        np_spec = FURunSpec(**r0["spec"])
        cfg_np = resolve_config(npM, np_spec, npres)
        a = {"stage1_run": r0["run_id"], "stage1_overrides": r0["spec"]["overrides"],
             "stage1_config_hash": r0["config_hash"],
             "recomputed_stage1_hash_ok": sha256_obj(cfg_np) == r0["config_hash"]}
        if not a["recomputed_stage1_hash_ok"]:
            bad(f"{arm}: Stage 1 config recomputed from the NP matrix does not match the frozen manifest")
        mf = ROOT / ref["results"] / "runs" / r0["run_id"] / "manifest.json"
        if mf.exists():
            a["stage1_run_manifest_hash_ok"] = read_json(mf).get("config_hash") == r0["config_hash"]
            if not a["stage1_run_manifest_hash_ok"]:
                bad(f"{arm}: the Stage 1 run's recorded config hash differs from its frozen manifest row")
        lr_run = plan_one(M, res, arm, lr0, s0, False)
        cfg_lr = resolve_config(M, lr_run.spec, res)
        d = config_diff(cfg_np, cfg_lr)
        a.update({"lr_run_at_stage1_seed": lr_run.spec.run_id, "lr_config_hash": lr_run.config_hash,
                  "same_config_hash": lr_run.config_hash == r0["config_hash"], "differing_keys": sorted(d),
                  "diff": d})
        if d or lr_run.config_hash != r0["config_hash"]:
            bad(f"{arm}: confirm run at lr {lr0:g}, seed {s0} differs from {r0['run_id']} in {sorted(d)}")
        per_seed = {}
        for s in sorted({conf[0], conf[-1]}):
            sp = FURunSpec(**{**r0["spec"], "seed": s, "run_id": r0["run_id"].rsplit(".s", 1)[0] + f".s{s}"})
            ds = config_diff(resolve_config(npM, sp, npres), resolve_config(M, plan_one(M, res, arm, lr0, s, False).spec, res))
            per_seed[str(s)] = sorted(ds)
            if ds:
                bad(f"{arm}: confirm seed {s} differs from the Stage 1 recipe at that seed in {sorted(ds)}")
        a["confirm_seed_differing_keys"] = per_seed
        other = {}
        for lr in L["lr_grid"]:
            if float(lr) == lr0:
                continue
            ks = sorted(config_diff(cfg_np, resolve_config(M, plan_one(M, res, arm, lr, s0, False).spec, res)))
            other[lr_tag(lr)] = ks
            if ks != ["actor_lr"]:
                bad(f"{arm}: lr {lr:g} differs from Stage 1 in {ks}, expected actor_lr only")
        a["other_lr_differing_keys"] = other
        pil = plan_one(M, res, arm, lr0, s0, True)
        pk = sorted(config_diff(cfg_np, resolve_config(M, pil.spec, res)))
        a["pilot_differing_keys"] = pk
        if set(pk) - set(PILOT_EVAL_KEYS):
            bad(f"{arm}: lr pilot at lr {lr0:g} differs from Stage 1 beyond the eval keys: {pk}")
        out["arms"][arm] = a
    return out


def _paths_differing(a, b, prefix: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            p = f"{prefix}.{k}" if prefix else str(k)
            out += [p] if (k in a) != (k in b) else _paths_differing(a[k], b[k], p)
        return out
    return [] if canonical_json(to_jsonable(a)) == canonical_json(to_jsonable(b)) else [prefix or "<root>"]


def regeneration_diff(M: dict) -> list[str]:
    """Dotted keys where the matrix differs from build_matrix() of its recorded source matrix (an edit after
    `init`), plus a note if the source matrix itself changed; [] = the matrix is exactly the generated one."""
    sm = M["lr_followup"]["source_matrix"]
    src = Path(sm["path"]) if Path(sm["path"]).is_absolute() else ROOT / sm["path"]
    if not src.exists():
        return [f"source matrix {src} missing"]
    out = [] if sha256_file(src) == sm["sha256"] else [f"source matrix {src} changed since init"]
    return out + _paths_differing(_norm(build_matrix(load_matrix(src), src)), _norm(M))


def pilot_matrix_check(M: dict, res: dict) -> dict:
    """Before any pilot launch: the Stage 1 recipe identity (as at freeze) and the regeneration check, so a matrix
    edited after `init` (or one that never met the identity) is refused before 80 runs, not at freeze."""
    ident = stage1_identity(M, res)
    regen = regeneration_diff(M)
    probs = [f"Stage 1 recipe identity: {p}" for p in ident["problems"]]
    probs += [f"matrix differs from its generation from the NP matrix at {', '.join(regen[:8])}"
              + (f" (+{len(regen) - 8} more)" if len(regen) > 8 else "")] if regen else []
    return {"ok": not probs, "problems": probs, "stage1_identity_ok": ident["ok"], "regeneration_diff": regen}


# ----------------------------------------------------------------------------
# Stage L0 selection
# ----------------------------------------------------------------------------


def lr_row(by_seed: dict, J_random: float) -> dict:
    """by_seed {seed: (auc, state)} -> the selection-table row of one (arm, lr); failed / non-finite = J_random."""
    used, failed = {}, {}
    for s, (a, st) in sorted(by_seed.items()):
        ok = st == "complete" and a is not None and math.isfinite(a)
        used[int(s)] = float(a) if ok else float(J_random)
        if not ok:
            failed[int(s)] = st if st != "complete" else "complete, non-finite AUC"
    v = np.array(list(used.values()), dtype=float)
    n = len(v)
    sd = float(v.std(ddof=1)) if n > 1 else float("nan")
    fin = [used[s] for s in used if s not in failed]
    return {"n": n, "mean": float(v.mean()) if n else float("nan"), "sd": sd,
            "se": sd / math.sqrt(n) if n > 1 else float("nan"), "n_failed": len(failed), "failed": failed,
            "auc_by_seed": used, "mean_complete_only": float(np.mean(fin)) if fin else float("nan"),
            "n_complete": len(fin)}


def choose(table: dict) -> dict:
    """table {lr (float): lr_row}: best mean; lrs with mean >= best - SE(best) tie; the smallest tied lr wins.  A
    non-finite SE (n < 2) ties nothing but the best."""
    lrs = sorted(table)
    if not lrs:
        raise ValueError("empty selection table")
    best = max(lrs, key=lambda lr: (table[lr]["mean"], -lr))        # exact ties of the mean -> smaller lr first
    se = table[best]["se"]
    thr = table[best]["mean"] - (se if math.isfinite(se) else 0.0)
    ties = [lr for lr in lrs if table[lr]["mean"] >= thr]
    return {"best_lr": best, "best_mean": table[best]["mean"], "best_se": se, "tie_threshold": thr, "ties": ties,
            "chosen": min(ties)}


def pilot_outcomes(M: dict, roots: LRRoots, res: dict, errors_as_failures: bool = False) -> tuple[dict, list[str]]:
    """{run_id: {arm, lr, seed, state, auc, code_hash, config_hash}} of every planned pilot, and the problems that
    block a selection: a pilot not terminal-selectable, without a manifest, on other training code than the frozen
    hash, or with a config other than its plan's."""
    L = M["lr_followup"]
    want = L["training_code_hash"]
    ok_states = SELECTABLE + (("error",) if errors_as_failures else ())
    out, errs = {}, []
    for r in pilot_plan(M, res):
        rid = r.spec.run_id
        run = load(roots.results / "runs" / rid)
        st = run["status"] if run["status"] != "missing" else None
        man = run["manifest"] or {}
        row = {**{k: r.extra[k] for k in ("arm", "lr", "seed")}, "state": st or "not_started",
               "code_hash": man.get("code_hash"), "config_hash": man.get("config_hash"),
               "planned_config_hash": r.config_hash}
        if man.get("matrix_check_waived"):               # `pilot --skip-stage1-identity` (smoke matrices)
            row["matrix_check_waived"] = True
        if st not in ok_states:
            hint = {"error": " (rerun pilot with --retry-errors, or select --errors-as-failures)",
                    "budget_censored": " (never ran: fix the budget cause, then rerun pilot with --retry-censored)"}
            errs.append(f"pilot {rid} is {st or 'not started'}" + hint.get(st, ""))
        elif not run["manifest"]:
            errs.append(f"pilot {rid} ({st}) has no manifest")
        else:
            if man.get("code_hash") != want:
                errs.append(f"pilot {rid} used training code {man.get('code_hash')}, frozen {want}")
            if man.get("config_hash") != r.config_hash:
                errs.append(f"pilot {rid} ran config {man.get('config_hash')}, planned {r.config_hash}")
        row["auc"] = float(run_summary(run)["undisc_auc"]) if st == "complete" else float("nan")
        out[rid] = row
    return out, errs


def compute_selection(M: dict, roots: LRRoots, res: dict, errors_as_failures: bool = False) -> tuple[dict, list[str]]:
    L = M["lr_followup"]
    J = float(L["reference"]["J_random"])
    runs, errs = pilot_outcomes(M, roots, res, errors_as_failures)
    now = followup_code_hash()
    if now != L["training_code_hash"]:
        errs.append(f"training code {now} differs from the frozen code hash {L['training_code_hash']}")
    arms = {}
    for arm, method in methods(M).items():
        table = {}
        for lr in L["lr_grid"]:
            by = {v["seed"]: (v["auc"], v["state"]) for v in runs.values() if v["arm"] == arm and v["lr"] == float(lr)}
            table[float(lr)] = lr_row(by, J)
        c = choose(table)
        arms[arm] = {"method": method, "table": {lr_tag(lr): {"lr": lr, **t} for lr, t in table.items()},
                     "best_lr": lr_tag(c["best_lr"]), "best_mean": c["best_mean"], "best_se": c["best_se"],
                     "tie_threshold": c["tie_threshold"], "ties": [lr_tag(x) for x in c["ties"]],
                     "chosen": lr_tag(c["chosen"]), "chosen_lr": c["chosen"]}
    lr_off, lr_on = arms["off"]["chosen_lr"], arms["on"]["chosen_lr"]
    sel = {"schema": "np_lr_selection_v1", "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "rule": L["selection"]["rule"], "J_random": J, "grid": [float(x) for x in L["lr_grid"]],
           "pilot_seeds": seeds_of(M, L["pilot"]["seeds"]), "arms": arms, "lr_off": lr_off, "lr_on": lr_on,
           "replication_of_F1": lr_off == lr_on == float(L["stage1_lr"]), "errors_as_failures": bool(errors_as_failures),
           "pilot_runs": runs, "training_code_hash": L["training_code_hash"], "code_hash_now": now,
           "inputs": {"experiment_matrix.yaml": sha256_file(roots.matrix),
                      "pilot_resolutions.json": sha256_file(roots.resolutions),
                      "LR_DESIGN.md": sha256_file(roots.design) if roots.design.exists() else None},
           "complete": not errs}
    return sel, errs


def decision(sel: dict) -> dict:
    """The parts of a selection the freeze must reproduce (everything but the timestamp)."""
    return _norm({k: v for k, v in sel.items() if k != "computed_utc"})


def select(M: dict, roots: LRRoots, res: dict, errors_as_failures: bool = False, log=print) -> int:
    if is_frozen(roots):
        log("[refuse] the lr follow-up is frozen: the selection is closed")
        return 2
    sel, errs = compute_selection(M, roots, res, errors_as_failures)
    if errs:
        for e in errs[:30]:
            log(f"[refuse] {e}")
        log(f"{len(errs)} problem(s): no selection written")
        return 2
    write_json(roots.selection, sel)
    for arm, a in sel["arms"].items():
        log(f"{arm} ({a['method']}): " + ", ".join(f"{k}: {t['mean']:.1f}+-{t['se']:.1f} (n={t['n']}, failed "
                                                    f"{t['n_failed']})" for k, t in a["table"].items())
            + f" -> best {a['best_lr']}, ties {a['ties']}, chosen {a['chosen']}")
    log(f"wrote {roots.selection}: lr*_off = {sel['lr_off']:g}, lr*_on = {sel['lr_on']:g}"
        + (" (replication of F1)" if sel["replication_of_F1"] else ""))
    return 0


# ----------------------------------------------------------------------------
# freeze and verify
# ----------------------------------------------------------------------------


def frozen_inputs(roots: LRRoots) -> dict:
    return {"LR_DESIGN.md": roots.design, "experiment_matrix.yaml": roots.matrix,
            "pilot_resolutions.json": roots.resolutions, "selection.json": roots.selection}


def analysis_code_hashes() -> dict:
    return {rel: sha256_file(PKG / rel) if (PKG / rel).exists() else "<missing>" for rel in ANALYSIS_CODE}


def analysis_code_changes(pre: dict) -> list[str]:
    frozen = pre.get("analysis_code") or {}
    if not frozen:
        return ["preregistration has no analysis-code hashes"]
    now = analysis_code_hashes()
    return sorted(rel for rel in set(frozen) | set(now) if frozen.get(rel) != now.get(rel))


def endpoints(M: dict) -> dict:
    A = M["lr_followup"]["analysis"]
    return {
        "primary": "undiscounted stochastic-policy eval-return AUC over env steps / N: step 0, after calibration, each "
                   "10 % of N, final (12 points); trapezoid at the actual eval steps on [0, N] (sc_rl.followup."
                   "analysis.summarize undisc_auc); NaN unless the run completed (the Stage 1 endpoint)",
        "effect": A["effect"],
        "test": f"two-sided Monte Carlo sign-flip on mean d, {A['signflip']['flips']} flips, numpy default_rng("
                f"{A['signflip']['seed']}) (sc_rl.next_phase.stats.sign_flip_mc), alpha = {A['alpha']}; "
                + A["family"],
        "intervals": f"{A['ci_level']:.0%} paired t; percentile bootstrap ({A['bootstrap']['resamples']} resamples, "
                     f"seed {A['bootstrap']['seed']})",
        "equivalence": f"paired-t CI inside +-{A['equivalence_margin']}",
        "large_effect": f"large effect excluded iff the paired-t CI is inside +-{A['large_effect_margin']} (F1's "
                        "Hopper rule); reported always, read only in the replication case (lr*_off = lr*_on = "
                        "stage1_lr)",
        "secondary": {"metrics": A["secondary"], "inference": "CI only",
                      "unstable": "final improvement over J_rand < 1/2 of the best interval-eval improvement "
                                  "(sc_rl.next_phase.stats.unstable)"},
        "failures": "complete pairs only, per-arm failure counts; sensitivity: rank test with failed runs at the worst "
                    "rank (sc_rl.next_phase.stats.worst_rank_test)",
        "procedure": "sc_rl.next_phase.lr_followup.analyze (`run_lr.py analyze`), hashed in analysis_code"}


def _write(path: Path, obj) -> None:
    write_json(path, obj)
    path.with_suffix(".sha256").write_text(f"{sha256_file(path)}  {path.name}\n")


def freeze_problems(M: dict, roots: LRRoots, res: dict, sel: dict, skip_identity: bool) -> tuple[list[str], dict]:
    errs = []
    for n, p in frozen_inputs(roots).items():
        if not p.exists():
            errs.append(f"{n} missing ({p})")
    if errs:
        return errs, {}
    for n in ("experiment_matrix.yaml", "pilot_resolutions.json", "LR_DESIGN.md"):
        if sel.get("inputs", {}).get(n) != sha256_file(frozen_inputs(roots)[n]):
            errs.append(f"{n} changed since the selection was computed")
    now, probs = compute_selection(M, roots, res, bool(sel.get("errors_as_failures")))
    errs += probs
    if decision(now) != decision(sel):
        errs.append("selection.json differs from a recomputation from the pilot runs (rerun `select`)")
    ident = stage1_identity(M, res)
    if not ident["ok"]:
        if skip_identity:
            ident["waived"] = True
        else:
            errs += [f"Stage 1 recipe identity: {p}" for p in ident["problems"]]
    waived_pilots = sorted(rid for rid, v in sel.get("pilot_runs", {}).items() if v.get("matrix_check_waived"))
    if waived_pilots:
        ident["pilot_matrix_check_waived"] = len(waived_pilots)
        if skip_identity:
            ident["waived"] = True
        else:
            errs.append(f"{len(waived_pilots)} pilots ran with the matrix check waived (pilot --skip-stage1-identity),"
                        f" e.g. {waived_pilots[0]}; freeze needs --skip-stage1-identity too (a recorded deviation)")
    return errs, ident


def freeze(M: dict, roots: LRRoots, res: dict, force: bool = False, skip_identity: bool = False, log=print) -> int:
    if not roots.selection.exists():
        log("[refuse] selection.json missing: run `select` after the pilots")
        return 2
    sel = read_json(roots.selection)
    errs, ident = freeze_problems(M, roots, res, sel, skip_identity)
    if errs:
        for e in errs[:30]:
            log(f"[refuse] {e}")
        return 2
    L = M["lr_followup"]
    runs = confirm_plan(M, res, float(sel["lr_off"]), float(sel["lr_on"]))
    started = [r.spec.run_id for r in runs if status(roots.results, r.spec.run_id) is not None]
    if started:
        log(f"[refuse] {len(started)} confirm runs already started, e.g. {started[:2]}")
        return 2
    if is_frozen(roots):
        if not force:
            log("[refuse] already frozen (--force-refreeze only before any confirm run started)")
            return 2
        old = read_json(roots.manifest)["runs"] if roots.manifest.exists() else []
        st = [r["run_id"] for r in old if status(roots.results, r["run_id"]) is not None]
        if st:
            log(f"[refuse] {len(st)} runs of the existing manifest already started, e.g. {st[:2]}; never refreeze")
            return 2
        log("[force-refreeze] no run of the existing manifest has started; overwriting")
    man = {"scope": "next_phase_lr", "n_runs": len(runs), "runs": [manifest_row(r) for r in runs],
           "nominal_total": sum(r.nominal for r in runs), "max_overshoot_total": sum(r.max_batch for r in runs)}
    A = L["analysis"]
    pre = {"scope": "next_phase_lr", "frozen_unix": time.time(),
           "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "trigger": L.get("trigger"),
           "files": {n: {"path": str(p), "sha256": sha256_file(p)} for n, p in frozen_inputs(roots).items()},
           "frozen_input_copies": str(roots.copies), "code_hash": followup_code_hash(),
           "required_code_hash": L["training_code_hash"], "analysis_code": analysis_code_hashes(),
           "versions": version_info(),
           "recipe": {k: L[k] for k in ("task", "algo", "methods", "lag", "tis_cap", "critic_level",
                                        "critic_overrides", "aux_k")},
           "lr_grid": [float(x) for x in L["lr_grid"]], "stage1_lr": float(L["stage1_lr"]),
           "selection": {k: sel[k] for k in ("rule", "J_random", "grid", "pilot_seeds", "arms", "errors_as_failures")},
           "selection_sha256": sha256_file(roots.selection),
           "lr_off": float(sel["lr_off"]), "lr_on": float(sel["lr_on"]),
           "replication_of_F1": bool(sel["replication_of_F1"]),
           "arms": {a: {"method": L["methods"][a], "actor_lr": float(sel[f"lr_{a}"])} for a in ("off", "on")},
           "seeds": {"pilot": sel["pilot_seeds"], "confirm": seeds_of(M, L["confirm"]["seeds"])},
           "blocks": {"pilot": L["pilot"], "confirm": L["confirm"]},
           "endpoints": endpoints(M),
           "analysis": {"flips": int(A["signflip"]["flips"]), "signflip_seed": int(A["signflip"]["seed"]),
                        "two_sided": bool(A["signflip"]["two_sided"]), "alpha": float(A["alpha"]),
                        "ci_level": float(A["ci_level"]), "bootstrap_resamples": int(A["bootstrap"]["resamples"]),
                        "bootstrap_seed": int(A["bootstrap"]["seed"]),
                        "equivalence_margin": float(A["equivalence_margin"]),
                        "large_effect_margin": float(A["large_effect_margin"]), "secondary": list(A["secondary"])},
           "reference": {k: float(v) for k, v in L["reference"].items()}, "readings": list(L["readings"]),
           "stage1_identity": ident,
           "pilot_run_code_hashes": {rid: v["code_hash"] for rid, v in sel["pilot_runs"].items()},
           "pilot_run_config_hashes": {rid: v["config_hash"] for rid, v in sel["pilot_runs"].items()},
           "budget": M["budget"], "budget_used_at_freeze": budget_state(M, roots.results),
           "run_counts": {"n_runs": len(runs), "pairs": len(runs) // 2}}
    if abs(pre["analysis"]["alpha"] - (1 - pre["analysis"]["ci_level"])) > 1e-12:
        log("[refuse] alpha and ci_level disagree")
        return 2
    pre["run_manifest_sha256_of_content"] = sha256_obj(man)
    roots.copies.mkdir(parents=True, exist_ok=True)
    for n, p in frozen_inputs(roots).items():
        shutil.copyfile(p, roots.copies / n)
    _write(roots.prereg, pre)
    _write(roots.manifest, man)
    log(f"frozen lr follow-up: {man['n_runs']} runs ({len(runs) // 2} pairs), {man['nominal_total'] / 1e6:.0f}M nominal; "
        f"lr*_off {pre['lr_off']:g}, lr*_on {pre['lr_on']:g}" + (" (replication of F1)" if pre["replication_of_F1"] else "")
        + ("; Stage 1 recipe identity WAIVED" if ident.get("waived") else ""))
    return 0


def verify(roots: LRRoots) -> list[str]:
    """Every hash confirm depends on: sidecars, manifest content, frozen inputs, training code."""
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
            c = roots.copies / n
            ok = c.exists() and sha256_file(c) == pre["files"][n]["sha256"]
            errs.append(f"{n} changed since freeze" + (f" (the frozen bytes are in {c}; copy them back)" if ok else ""))
    now = followup_code_hash()
    if pre["code_hash"] != now or pre["required_code_hash"] != now:
        errs.append(f"training code changed since freeze ({pre['code_hash']} -> {now})")
    return errs


def frozen_runs(roots: LRRoots) -> list[Planned]:
    return [planned_from_row(r) for r in read_json(roots.manifest)["runs"]]


# ----------------------------------------------------------------------------
# Stage L1 analysis
# ----------------------------------------------------------------------------


def run_audit(results: Path, pre: dict, rows: list[dict]) -> dict:
    code, cfg, n = [], [], 0
    for r in rows:
        mf = Path(results) / "runs" / r["run_id"] / "manifest.json"
        if not mf.exists():
            continue
        m = read_json(mf)
        n += 1
        if m.get("code_hash") != pre["code_hash"]:
            code.append({"run_id": r["run_id"], "code_hash": m.get("code_hash")})
        if m.get("config_hash") != r["config_hash"]:
            cfg.append({"run_id": r["run_id"], "config_hash": m.get("config_hash")})
    return {"checked": n, "frozen_code_hash": pre["code_hash"], "code_hash_mismatch": code,
            "config_hash_mismatch": cfg}


def collect(results: Path, pre: dict, rows: list[dict], invalid: set[str]) -> dict:
    """{arm: {seed: {state, metrics, unstable}}}; metrics NaN unless complete and audit-valid."""
    J = float(pre["reference"]["J_random"])
    out: dict = {"off": {}, "on": {}}
    for row in rows:
        rid, arm, seed = row["run_id"], row["lr"]["arm"], int(row["spec"]["seed"])
        run = load(Path(results) / "runs" / rid)
        st = run["status"] if run["status"] != "missing" else None
        v = {"run_id": rid, "state": st or "not_started", "audit_invalid": rid in invalid}
        if st == "complete" and rid not in invalid:
            s = run_summary(run)
            v.update({k: float(s.get(k, float("nan"))) for k in ("undisc_auc", *SECONDARY)})
            v["unstable"] = ST.unstable(run["evals"], J)
        else:
            v.update({k: float("nan") for k in ("undisc_auc", *SECONDARY)})
            v["unstable"] = None
        out[arm][seed] = v
    return out


def metric(arm: dict, key: str = "undisc_auc") -> dict:
    return {s: v[key] for s, v in arm.items()}


def arm_counts(arm: dict) -> dict:
    c = {"planned": len(arm), "complete_valid": 0, "failed": 0, "unfinished": 0, "audit_invalid": 0,
         "failed_states": {}}
    for v in arm.values():
        if v["audit_invalid"]:
            c["audit_invalid"] += 1
        elif v["state"] == "complete":
            c["complete_valid"] += 1
        elif v["state"] in TERMINAL:
            c["failed"] += 1
            c["failed_states"][v["state"]] = c["failed_states"].get(v["state"], 0) + 1
        else:
            c["unfinished"] += 1
    return c


def _terminal_valid(arm: dict) -> dict:
    return {s: v["undisc_auc"] for s, v in arm.items() if v["state"] in TERMINAL and not v["audit_invalid"]}


def reading(prim: dict, alpha: float, delta: float, replication: bool, large: float | None = None) -> dict:
    """The mechanical reading of LR_DESIGN.md "Allowed readings" on the primary summary.  In the replication case
    (lr*_off = lr*_on = stage1_lr) L1 "is read as" F1: F1's Hopper large-effect rule (CI within +-large) is added
    to the readings; otherwise large_effect_excluded is reported but not read."""
    if not prim.get("n") or "sign_flip" not in prim:
        return {"readings": ["no complete pairs: nothing to read"], "survives": False, "equivalent": False,
                "harm": False, "large_effect_excluded": None, "replication_of_F1": replication}
    p, mean = float(prim["sign_flip"]["p"]), float(prim["mean"])
    lo, hi = prim["t_ci"]
    lo, hi = float(lo), float(hi)
    finite = math.isfinite(lo) and math.isfinite(hi)
    survives = mean > 0 and p < alpha
    equivalent = finite and -delta <= lo and hi <= delta
    large_excl = (finite and -large <= lo and hi <= large) if large else None
    harm = mean < 0 and p < alpha
    rs = []
    if survives:
        rs.append("SC's Hopper benefit survives per-arm lr tuning")
    if equivalent:
        rs.append("the benefit is equivalent to what lr tuning gives SC-off (SC is not needed when lr is tuned)")
    if harm:
        rs.append("harm after tuning")
    if not rs:
        rs.append("inconclusive")
    if replication and large:
        rs.append(f"large effect excluded (CI within +-{large:.1f} = +-2 delta)" if large_excl else
                  f"large effect not excluded (CI not within +-{large:.1f} = +-2 delta)")
    if replication:
        rs = [f"replication of F1 on new seeds (lr*_off = lr*_on = 1e-3): {r}" for r in rs]
    return {"readings": rs, "survives": survives, "equivalent": equivalent, "harm": harm,
            "large_effect_excluded": large_excl, "large_margin": large, "p": p, "mean": mean,
            "t_ci": [lo, hi], "alpha": alpha, "delta": delta, "replication_of_F1": replication}


def pilot_curves(results: Path, pre: dict) -> dict:
    """Descriptive: per arm and lr, the mean undiscounted eval return at each eval index over complete pilots."""
    out: dict = {}
    for arm, a in pre.get("selection", {}).get("arms", {}).items():
        for tag in a["table"]:
            out.setdefault(arm, {})[tag] = {"n_curves": 0, "env_steps": [], "mean_return": []}
    for rid in pre.get("pilot_run_code_hashes", {}):
        run = load(Path(results) / "runs" / rid)
        if run["status"] != "complete" or not run["manifest"]:
            continue
        sp = run["manifest"]["run"]
        arm = "on" if sp["method"] == pre["recipe"]["methods"]["on"] else "off"
        tag = lr_tag(float(sp["overrides"]["actor_lr"]))
        x, y = curve(run["evals"], "undisc_return")
        c = out.setdefault(arm, {}).setdefault(tag, {"n_curves": 0, "env_steps": [], "mean_return": []})
        c.setdefault("_xs", []).append(x)
        c.setdefault("_ys", []).append(y)
    for arm in out.values():
        for c in arm.values():
            xs, ys = c.pop("_xs", []), c.pop("_ys", [])
            n = min((len(x) for x in xs), default=0)
            if n:
                c["n_curves"] = len(xs)
                c["env_steps"] = np.mean([x[:n] for x in xs], axis=0).tolist()
                c["mean_return"] = np.mean([y[:n] for y in ys], axis=0).tolist()
    return out


def analyze(roots: LRRoots, pre: dict, problems: list[str]) -> dict:
    an = pre["analysis"]
    alpha, level = float(an["alpha"]), float(an["ci_level"])
    flips, fseed, n_boot = int(an["flips"]), int(an["signflip_seed"]), int(an["bootstrap_resamples"])
    delta = float(pre["reference"]["delta"])
    large = float(an["large_effect_margin"])
    rows = read_json(roots.manifest)["runs"]
    audit = run_audit(roots.results, pre, rows)
    invalid = {x["run_id"] for x in audit["code_hash_mismatch"] + audit["config_hash_mismatch"]}
    vals = collect(roots.results, pre, rows, invalid)
    on, off = vals["on"], vals["off"]
    states = [v["state"] for a in vals.values() for v in a.values()]
    n_term = sum(s in TERMINAL for s in states)
    pr = ST.paired(metric(on), metric(off))
    prim = ST.summarize(pr["d"], delta=delta, equiv=delta, large=large, flips=flips, seed=fseed, n_boot=n_boot,
                        level=level)
    sens = ST.worst_rank_test(_terminal_valid(on), _terminal_valid(off), flips, fseed)
    sec = {}
    for k in SECONDARY:
        sec[k] = ST.summarize(ST.paired(metric(on, k), metric(off, k))["d"], flips=0, n_boot=n_boot, level=level)
    ua = {a: [v["unstable"] for v in arm.values() if v["unstable"] is not None] for a, arm in (("on", on), ("off", off))}
    sec["unstable_rate"] = {a: {"n": len(x), "rate": float(np.mean(x)) if x else float("nan")} for a, x in ua.items()}
    ind = lambda arm: {s: float(v["unstable"]) if v["unstable"] is not None else float("nan")  # noqa: E731
                       for s, v in arm.items()}
    sec["unstable_paired_diff"] = ST.summarize(ST.paired(ind(on), ind(off))["d"], flips=0, n_boot=n_boot, level=level)
    arm_means = {a: {"mean_auc_complete_pairs": float(np.mean([metric(arm)[s] for s in pr["seeds"]])) if pr["seeds"]
                     else float("nan"), "actor_lr": pre["arms"][a]["actor_lr"], "method": pre["arms"][a]["method"]}
                 for a, arm in (("off", off), ("on", on))}
    read = reading(prim, alpha, delta, bool(pre["replication_of_F1"]), large)
    interim = n_term < len(states)
    return {"schema": "np_lr_followup_analysis_v1", "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "preregistration_frozen_utc": pre.get("frozen_utc"), "as_preregistered": not problems,
            "deviations": problems, "interim": interim, "runs": {"frozen": len(states), "terminal": n_term},
            "audit": audit, "lr_off": pre["lr_off"], "lr_on": pre["lr_on"],
            "replication_of_F1": pre["replication_of_F1"],
            "rules": {"alpha": alpha, "ci_level": level, "flips": flips, "signflip_seed": fseed,
                      "bootstrap_resamples": n_boot, "equivalence_margin": delta, "large_effect_margin": large,
                      "endpoints": pre["endpoints"],
                      "readings_allowed": pre["readings"]},
            "primary": {**prim, "counts": {"on": arm_counts(on), "off": arm_counts(off)},
                        "pairs_missing_or_failed": pr["missing_or_failed"],
                        "d_by_seed": {str(s): x for s, x in pr["d"].items()}, "arm_means": arm_means},
            "sensitivity_worst_rank": sens, "secondary": sec,
            "reading": {**read, "interim": interim,
                        "note": "INTERIM: not every frozen run is terminal" if interim else "complete set"},
            "pilot": {"selection": pre["selection"], "curves": pilot_curves(roots.results, pre),
                      "status": "descriptive only"},
            "stage1_identity": {"ok": pre["stage1_identity"].get("ok"), "waived": pre["stage1_identity"].get("waived", False)}}


def analysis_problems(roots: LRRoots) -> tuple[list[str], dict | None]:
    """(deviations, preregistration); deviations that make `analyze` refuse unless --allow-deviation."""
    if not roots.prereg.exists():
        return ["not frozen: nothing to analyse"], None
    errs = verify(roots)
    if any("sidecar" in e for e in errs):
        return errs, None
    pre = read_json(roots.prereg)
    problems = [f"frozen files: {e}" for e in errs]
    problems += [f"analysis code changed since freeze: {f}" for f in analysis_code_changes(pre)]
    si = pre["stage1_identity"]
    if si.get("waived"):
        problems.append("Stage 1 recipe identity was waived at freeze: " + "; ".join(si["problems"][:3])
                        + (f"; {si['pilot_matrix_check_waived']} pilots ran with the matrix check waived"
                           if si.get("pilot_matrix_check_waived") else ""))
    au = run_audit(roots.results, pre, read_json(roots.manifest)["runs"])
    problems += [f"run {x['run_id']}: training code {x['code_hash']} != frozen {pre['code_hash']}"
                 for x in au["code_hash_mismatch"]]
    problems += [f"run {x['run_id']}: config hash differs from the frozen manifest" for x in au["config_hash_mismatch"]]
    return problems, pre
