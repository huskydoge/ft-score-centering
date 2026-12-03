"""Next-phase planning: roots, seed specs, Stage 0 pilots, the gate-resolved cell table and the Stage 1 run list.

Everything here is a pure function of experiment_matrix.yaml (`next_phase:` section), pilot_resolutions.json and,
for Stage 1, the `resolved` part of gates.json, so re-planning reproduces the same run ids and config hashes and an
interrupted stage resumes instead of re-billing.

Run ids (DESIGN.md section 3): sc_rl.followup.config.make_run_id with tag f"c{cap:g}.{level}" (+ f".K{k}" for the
Gaussian task), i.e. fu.<block>.<task>.<method>.L<lag>.c<cap>.<level>[.K<k>].s<seed>.  `cap` is the cap the run
actually uses (c = 1 becomes 1.5 after a G1 fallback) and `level` the critic level it actually uses (W resolved to
D1 or D2), so an id names its training configuration.  The analysis cell id keeps the design's names instead,
f"{task}.{algo}.L{lag}.c{c}.{N|W|Z}" with the nominal c, so it is stable across gate outcomes.

Pairs: the SC-off and SC-on arm of a (cell, seed) differ only in `method`; their overrides are identical and they
are adjacent in the run list, so the follow-up executor (pair_key: block, task, seed, lag, overrides) admits them
atomically.  Order: (layer priority, seed index, task, layer, cell, method).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

from ..followup.config import ROOT, load_matrix
from ..followup.schedule import Planned, plan_run
from ..utils import read_json, write_json

CONFIGS = ROOT / "configs" / "next_phase"
RESULTS = ROOT / "results" / "next_phase"
FOLLOWUP_RESOLUTIONS = ROOT / "configs" / "followup" / "pilot_resolutions.json"
PILOT_BLOCK = "pilot_stress"                 # tuning eval seeds (sc_rl.followup.config.TUNING_PHASES)
NP_BLOCKS = ("np_A", "np_B", "np_C", "np_V", "np_lr")
CRITIC_TOKENS = ("N", "W", "Z")


@dataclass(frozen=True)
class Roots:
    """Configs and results roots of one NP study (the real ones, or a scratch copy for smoke tests)."""

    configs: Path = CONFIGS
    results: Path = RESULTS

    @property
    def matrix(self) -> Path:
        return self.configs / "experiment_matrix.yaml"

    @property
    def design(self) -> Path:
        return self.configs / "DESIGN.md"

    @property
    def gates(self) -> Path:
        return self.configs / "gates.json"

    @property
    def resolutions(self) -> Path:
        return self.configs / "pilot_resolutions.json"

    @property
    def prereg(self) -> Path:
        return self.configs / "preregistration.json"

    @property
    def manifest(self) -> Path:
        return self.configs / "run_manifest.json"


# ----------------------------------------------------------------------------
# matrix, seeds, resolutions
# ----------------------------------------------------------------------------


def expand_seeds(spec) -> list[int]:
    """A seed spec is a list of ints, a single int, or {start, n} (n consecutive seeds from start)."""
    if isinstance(spec, dict):
        if set(spec) != {"start", "n"}:
            raise ValueError(f"seed spec {spec!r}: expected keys start, n")
        return list(range(int(spec["start"]), int(spec["start"]) + int(spec["n"])))
    if isinstance(spec, (list, tuple)):
        return [int(s) for s in spec]
    if isinstance(spec, int):
        return [spec]
    raise ValueError(f"unsupported seed spec {spec!r}")


def seeds_of(M: dict, name) -> list[int]:
    return expand_seeds(M["seeds"][name] if isinstance(name, str) else name)


def load_np_matrix(path: str | Path) -> dict:
    """The follow-up loader plus the NP contract: next_phase keys present, pilot configs well formed, NP seeds
    disjoint from the pilot seeds and from the follow-up confirmatory seeds."""
    M = load_matrix(path)
    np_ = M.get("next_phase")
    if not np_:
        raise ValueError("matrix has no next_phase section")
    for k in ("lags", "reference", "critic_levels", "weak_candidates", "pilots", "gates", "layers", "interactions",
              "practical", "equivalence", "dose_response"):
        if k not in np_:
            raise ValueError(f"next_phase missing {k!r}")
    pilot = set(seeds_of(M, np_["pilots"]["seeds"]))
    old = set(seeds_of(M, "main10"))
    for lay in np_["layers"]:
        s = set(seeds_of(M, lay["seeds"]))
        if s & pilot or s & old:
            raise ValueError(f"layer {lay['name']}/{lay['task']}: seeds overlap pilot or follow-up seeds")
        if lay["name"] not in NP_BLOCKS:
            raise ValueError(f"layer name {lay['name']!r} is not an NP block {NP_BLOCKS}")
        for c, crit in lay["cells"]:
            if crit not in CRITIC_TOKENS:
                raise ValueError(f"cell critic {crit!r} not in {CRITIC_TOKENS}")
    for p in np_["practical"]:
        for c, crit, arm in (p["a"], p["b"]):
            arm_name(arm)
            if crit not in CRITIC_TOKENS:
                raise ValueError(f"practical contrast critic {crit!r} not in {CRITIC_TOKENS}")
    for task, algo, lag, cap, level in np_["pilots"]["configs"]:
        if level not in np_["critic_levels"]:
            raise ValueError(f"pilot level {level!r} unknown")
        if algo == "vtrace" and float(cap) != vtrace_cap(M):
            raise ValueError("V-trace pilots use the method's pg_rho_bar as cap")
    return M


def arm_name(v) -> str:
    """"on" / "off" for a practical-contrast arm token.  YAML 1.1 (PyYAML) reads the bare words on / off of
    experiment_matrix.yaml as the booleans True / False, so both spellings are accepted and normalised to the
    strings the run manifest uses (np.arm)."""
    if v is True or v == "on":
        return "on"
    if v is False or v == "off":
        return "off"
    raise ValueError(f"practical-contrast arm {v!r}: expected on / off")


def vtrace_cap(M: dict) -> float:
    return float(M["methods"]["vtrace"]["pg_rho_bar"])


def ensure_resolutions(roots: Roots, log=print) -> dict:
    """configs/<np>/pilot_resolutions.json: actor_lr and eval_len copied from the follow-up resolutions, and no
    aux_k (resolve_config would apply a global aux_k to every run; in NP K is a per-cell run override from G3)."""
    p = roots.resolutions
    if p.exists():
        res = read_json(p)
        if "aux_k" in res:
            raise ValueError(f"{p} must not contain aux_k (K is a run override in the next phase)")
        return res
    src = read_json(FOLLOWUP_RESOLUTIONS)
    res = {"actor_lr": src["actor_lr"], "eval_len": src["eval_len"],
           "note": "copied from configs/followup/pilot_resolutions.json (actor_lr: follow-up lr pilot; eval_len: "
                   "mean eval episode length, used only for eval-budget commitments). No aux_k: the Gaussian centre "
                   "K is a per-cell run override chosen by G3."}
    write_json(p, res)
    log(f"wrote {p}")
    return res


def methods_for(M: dict, algo: str) -> tuple[str, str]:
    """(SC-off, SC-on) method names of an algo, in the matrix's order."""
    off = [m for m, v in M["methods"].items() if v["algo"] == algo and not v.get("sc")]
    on = [m for m, v in M["methods"].items() if v["algo"] == algo and v.get("sc")]
    if len(off) != 1 or len(on) != 1:
        raise ValueError(f"algo {algo}: expected one SC-off and one SC-on method")
    return off[0], on[0]


def is_continuous(M: dict, task: str) -> bool:
    return M["tasks"][task]["action"] == "continuous"


def cap_tag(cap: float) -> str:
    return f"c{float(cap):g}"


def run_tag(cap: float, level: str, k: int | None) -> str:
    return f"{cap_tag(cap)}.{level}" + (f".K{int(k)}" if k is not None else "")


def pilot_key(task: str, algo: str, lag: int, cap: float, level: str) -> str:
    return f"{task}|{algo}|L{int(lag)}|{cap_tag(cap)}|{level}"


def k_key(task: str, algo: str, lag: int, cap: float) -> str:
    return f"{task}|{algo}|L{int(lag)}|{cap_tag(cap)}"


def cell_id(task: str, algo: str, lag: int, c, critic: str) -> str:
    return f"{task}.{algo}.L{int(lag)}.{cap_tag(c)}.{critic}"


def level_overrides(M: dict, level: str) -> dict:
    return copy.deepcopy(M["next_phase"]["critic_levels"][level])


# ----------------------------------------------------------------------------
# Stage 0 pilots
# ----------------------------------------------------------------------------


def pilot_configs(M: dict, fallback_tasks=()) -> list[tuple]:
    """(task, algo, lag, cap, level, nominal_c, fallback) for the declared pilots plus, per fallback task, the
    c = fallback_cap pilots of N, D1, D2, Z at the task's main lag (TIS+GAE)."""
    np_ = M["next_phase"]
    out = [(t, a, int(L), float(c), lv, 1 if float(c) < 2.0 else 2, False) for t, a, L, c, lv in np_["pilots"]["configs"]]
    fb = float(np_["pilots"]["fallback_cap"])
    for t in fallback_tasks:
        for lv in ("N", *np_["weak_candidates"], "Z"):
            out.append((t, "tis_gae", int(np_["lags"][t]), fb, lv, 1, True))
    return out


def pilot_plan(M: dict, res: dict, fallback_tasks=()) -> list[Planned]:
    """SC-off pilots: block and budget block pilot_stress (tuning eval seeds), full nominal length (pilot_steps),
    pilot eval, dense diag fractions; tis_cap = c for TIS+GAE (V-trace keeps pg_rho_bar = 1 from its method);
    hopper aux_k = pilots.hopper_aux_k (SC is off, so the centre is only logged).  Longest tasks first."""
    np_ = M["next_phase"]
    pl = np_["pilots"]
    seeds = seeds_of(M, pl["seeds"])
    runs = []
    for i, (task, algo, lag, cap, level, nc, fb) in enumerate(pilot_configs(M, fallback_tasks)):
        off, _ = methods_for(M, algo)
        k = int(pl["hopper_aux_k"]) if is_continuous(M, task) else None
        ov = level_overrides(M, level)
        if algo == "tis_gae":
            ov["tis_cap"] = cap
        ov["diag_fractions"] = list(pl["diag_fractions"])
        ov["eval"] = copy.deepcopy(M["pilot"]["pilot_eval"])
        if k is not None:
            ov["aux_k"] = k
        for s in seeds:
            r = plan_run(M, res, PILOT_BLOCK, PILOT_BLOCK, task, off, s, lag, 0,
                         nominal=int(M["tasks"][task]["pilot_steps"]), overrides=ov, tag=run_tag(cap, level, k),
                         eval_len=res.get("eval_len"))
            r.extra = {"kind": "pilot", "key": pilot_key(task, algo, lag, cap, level), "task": task, "algo": algo,
                       "lag": lag, "cap": cap, "level": level, "nominal_c": nc, "fallback": fb, "order": i}
            runs.append(r)
    runs.sort(key=lambda r: (-r.nominal, r.extra["order"], r.spec.seed))
    return runs


# ----------------------------------------------------------------------------
# gate-resolved cell table and Stage 1 runs
# ----------------------------------------------------------------------------


def cell_table(M: dict, resolved: dict) -> list[dict]:
    """Every Stage 1 cell with the cap / level it runs at, its K, and its label (DESIGN.md sections 4-5).

    Gated (TIS+GAE at the task's main lag): (c=1, N) by G1 at the normal threshold, with the c = 1.5 fallback
    replacing c = 1 in all of that task's c = 1 cells once tried (exploratory if 1.5 fails too); W and Z cells by
    G1 at the weak threshold at their own cap; W cells additionally by G2.  Not gated: c = 2 N, layer C, V-trace.
    A pending gate cannot be planned (freeze refuses before that); a gate without a declared pilot labels the cell
    exploratory.
    """
    np_ = M["next_phase"]
    tasks, g1, K = resolved["tasks"], resolved["g1"], resolved.get("K", {})
    cells = []
    for li, lay in enumerate(np_["layers"]):
        task, algo, lag = lay["task"], lay["algo"], int(lay["lag"])
        seeds = seeds_of(M, lay["seeds"])
        tr = tasks[task]
        for ci, (c, crit) in enumerate(lay["cells"]):
            reasons = []
            if algo == "vtrace":
                if float(c) != 1.0 or crit != "N":
                    raise ValueError("V-trace cells are (1, N): rho_bar = c_bar = pg_rho_bar = 1")
                cap = vtrace_cap(M)
            else:
                cap = float(tr["c1_cap"]) if float(c) == 1.0 else float(c)
            level = tr["W"] if crit == "W" else crit
            main_lag = lag == int(np_["lags"][task])
            if algo == "tis_gae" and main_lag:
                if float(c) == 1.0:
                    if tr["c1_status"] in ("pending", "fallback_required", "fallback_pending"):
                        raise ValueError(f"{task}: G1 for (c=1, N) is {tr['c1_status']}; cannot plan")
                    if tr["c1_exploratory"]:
                        reasons.append(f"G1: ({task}, c=1, N) {tr['c1_status']}")
                if crit in ("W", "Z"):
                    st = g1.get(pilot_key(task, algo, lag, cap, level), {"state": "not_planned"})["state"]
                    if st == "pending":
                        raise ValueError(f"G1 for {pilot_key(task, algo, lag, cap, level)} is pending")
                    if st != "pass":
                        reasons.append(f"G1: {level} at {cap_tag(cap)} {st} (weak threshold)")
                if crit == "W":
                    if tr["W_status"] == "pending":
                        raise ValueError(f"{task}: G2 pending")
                    if not tr["W_passed"]:
                        reasons.append(f"G2: no weak candidate passed the manipulation check ({tr['W_status']}); "
                                       f"W = {tr['W']}")
            k, kflag = None, False
            if is_continuous(M, task):
                kr = K.get(k_key(task, algo, lag, cap))
                if kr is None or kr.get("status") == "pending":
                    raise ValueError(f"G3 K for {k_key(task, algo, lag, cap)} missing or pending")
                k, kflag = int(kr["K"]), bool(kr.get("flagged", False))
            label = "exploratory" if reasons else "confirmatory"
            cells.append({"cell": cell_id(task, algo, lag, c, crit), "layer": lay["name"], "layer_index": li,
                          "cell_index": ci, "task": task, "algo": algo, "lag": lag, "c": float(c), "cap": cap,
                          "critic": crit, "level": level, "K": k, "K_flagged": kflag, "label": label,
                          "reasons": reasons, "declared_family": lay["family"],
                          "family": lay["family"] if label == "confirmatory" else None,
                          "priority": int(lay["priority"]), "seeds": seeds, "n": len(seeds),
                          "methods": list(methods_for(M, algo))})
    ids = [c["cell"] for c in cells]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate cell ids in next_phase.layers")
    return cells


def cell_overrides(M: dict, cell: dict) -> dict:
    ov = level_overrides(M, cell["level"])
    if cell["algo"] == "tis_gae":
        ov["tis_cap"] = float(cell["cap"])
    if cell["K"] is not None:
        ov["aux_k"] = int(cell["K"])
    return ov


def confirm_plan(M: dict, res: dict, cells: list[dict]) -> list[Planned]:
    """Both arms of every (cell, seed): identical overrides, adjacent, SC-off first; default eval and diag
    fractions (10 / 50 / 90 %), nominal length from the task."""
    runs = []
    for cell in cells:
        ov = cell_overrides(M, cell)
        tag = run_tag(cell["cap"], cell["level"], cell["K"])
        for si, s in enumerate(cell["seeds"]):
            for mi, m in enumerate(cell["methods"]):
                r = plan_run(M, res, cell["layer"], cell["layer"], cell["task"], m, s, cell["lag"], cell["priority"],
                             overrides=ov, tag=tag, eval_len=res.get("eval_len"))
                if r.skip_reason:
                    raise ValueError(f"{r.spec.run_id}: {r.skip_reason}")
                r.extra = {"kind": "confirm", "cell": cell["cell"], "label": cell["label"],
                           "arm": "on" if M["methods"][m].get("sc") else "off",
                           "sort": (cell["priority"], si, cell["task"], cell["layer_index"], cell["cell_index"], mi)}
                runs.append(r)
    runs.sort(key=lambda r: r.extra["sort"])
    ids = [r.spec.run_id for r in runs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate run ids in the confirm plan")
    return runs


def manifest_row(r: Planned) -> dict:
    """Planned.to_dict plus the NP cell metadata (ignored by the runner's frozen-manifest check)."""
    return {**r.to_dict(), "np": {k: v for k, v in r.extra.items() if k != "sort"}}


def planned_from_row(row: dict) -> Planned:
    from ..followup.config import FURunSpec

    p = Planned(FURunSpec(**row["spec"]), row["budget_block"], row["priority"], row["nominal_steps"],
                row["max_batch"], row["expected_eval_transitions"], row["config_hash"],
                worst_eval=int(row.get("worst_eval_transitions", 0)))
    p.extra = dict(row.get("np", {}))
    return p


def interaction_cells(M: dict, cells: list[dict]) -> list[tuple[dict, dict, dict]]:
    """(declaration, cell a, cell b) of the F2 contrasts d(a) - d(b), cells at the task's main lag, TIS+GAE."""
    by = {(c["task"], c["algo"], c["lag"], c["c"], c["critic"]): c for c in cells}
    out = []
    for it in M["next_phase"]["interactions"]:
        t, lag = it["task"], int(M["next_phase"]["lags"][it["task"]])
        a = by[(t, "tis_gae", lag, float(it["a"][0]), it["a"][1])]
        b = by[(t, "tis_gae", lag, float(it["b"][0]), it["b"][1])]
        out.append((it, a, b))
    return out


def families(M: dict, cells: list[dict]) -> dict:
    """F1 / F2 / F3 membership after the gates (exploratory cells excluded; Holm sized on what remains),
    practical contrasts (CI only) and the exploratory list with reasons."""
    f1 = [c["cell"] for c in cells if c["family"] == "F1"]
    f3 = [c["cell"] for c in cells if c["family"] == "F3"]
    f2, f2_out = [], []
    for it, a, b in interaction_cells(M, cells):
        e = {"task": it["task"], "a": a["cell"], "b": b["cell"], "contrast": "d(a) - d(b), per seed",
             "seeds": sorted(set(a["seeds"]) & set(b["seeds"]))}
        if a["label"] == b["label"] == "confirmatory":
            f2.append(e)
        else:
            f2_out.append({**e, "excluded_because": [x for x in (a, b) if x["label"] != "confirmatory"][0]["cell"]
                           + " is exploratory"})
    by = {(c["task"], c["algo"], c["lag"], c["c"], c["critic"]): c for c in cells}
    prac = []
    for p in M["next_phase"]["practical"]:
        t, lag = p["task"], int(M["next_phase"]["lags"][p["task"]])
        arms = []
        for c, crit, arm in (p["a"], p["b"]):
            cl = by[(t, "tis_gae", lag, float(c), crit)]
            arms.append({"cell": cl["cell"], "arm": arm_name(arm), "label": cl["label"]})
        prac.append({"task": t, "a": arms[0], "b": arms[1], "contrast": "arm a - arm b on shared seeds (CI only)"})
    return {"F1": {"members": f1, "holm_size": len(f1), "test": "mean d = AUC(SC-on) - AUC(SC-off)"},
            "F2": {"members": f2, "holm_size": len(f2), "excluded": f2_out},
            "F3": {"members": f3, "holm_size": len(f3), "test": "mean d"},
            "practical": prac,
            "exploratory": [{"cell": c["cell"], "reasons": c["reasons"]} for c in cells if c["label"] == "exploratory"]}


def plan_summary(runs: list[Planned]) -> dict:
    """Run counts by block and by cell (for dry runs, status and tests)."""
    by_block, by_cell = {}, {}
    for r in runs:
        by_block[r.spec.block] = by_block.get(r.spec.block, 0) + 1
        c = r.extra.get("cell", r.extra.get("key"))
        by_cell[c] = by_cell.get(c, 0) + 1
    return {"n_runs": len(runs), "by_block": by_block, "by_cell": by_cell,
            "nominal_total": sum(r.nominal for r in runs)}
