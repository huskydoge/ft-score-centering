"""NP conditional lr follow-up (configs/next_phase_lr/LR_DESIGN.md; sc_rl.next_phase.lr_followup): generated matrix,
pilot / confirm plans and ids, tuning vs confirmatory eval seeds, the Stage 1 np_B (1, N) recipe identity, pair
admission, the selection rule, select / freeze / verify / tamper, and the L1 analysis on synthetic runs (no env
steps)."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from sc_rl.followup import schedule as SCH
from sc_rl.followup.config import followup_code_hash, load_matrix, resolve_config
from sc_rl.next_phase import lr_followup as LR
from sc_rl.utils import read_json, sha256_file, sha256_obj, write_json

ROOT = Path(__file__).resolve().parents[2]
J = 15.530130371003093
DELTA = 56.50957265626965
QUIET = lambda *_: None  # noqa: E731


@pytest.fixture(scope="module")
def M():
    return yaml.safe_load(LR.matrix_text(LR.build_matrix(load_matrix(LR.NP_MATRIX), LR.NP_MATRIX)))


@pytest.fixture(scope="module")
def res():
    return read_json(LR.NP_RESOLUTIONS)


def _run_lr():
    spec = importlib.util.spec_from_file_location("np_run_lr", ROOT / "scripts" / "next_phase" / "run_lr.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------
# matrix
# ----------------------------------------------------------------------------


def test_generated_matrix(M):
    src = load_matrix(LR.NP_MATRIX)
    assert "next_phase" not in M and M["study"] == "score_centering_next_phase_lr"
    assert M["budget"]["blocks"] == {"pilot_stress": 170_000_000, "np_lr": 850_000_000, "reserve": 100_000_000}
    assert M["budget"]["train_transitions"] == 1_120_000_000 and "diag_transitions" not in M["budget"]
    # worst-case eval: 80 pilots x pilot eval + 400 confirm runs x full eval, every episode at the horizon
    worst = 80 * SCH.expected_eval(M, "hopper", 1000, M["pilot"]["pilot_eval"]) + 400 * SCH.expected_eval(M, "hopper", 1000)
    assert worst <= M["budget"]["eval_transitions"]
    assert M["seeds"]["lr_pilot"] == {"start": 0, "n": 10} and M["seeds"]["np_lr"] == {"start": 500, "n": 200}
    for k in ("defaults", "tasks", "methods", "resources", "frozenlake", "pilot", "analysis"):
        assert M[k] == src[k], k                                                 # the recipe is untouched
    assert {k: v for k, v in M["seeds"].items() if k not in ("lr_pilot", "np_lr")} == src["seeds"]
    L = M["lr_followup"]
    assert L["lr_grid"] == [5e-4, 1e-3, 2e-3, 4e-3] and L["stage1_lr"] == 1e-3
    assert (L["task"], L["lag"], L["tis_cap"], L["critic_level"], L["critic_overrides"], L["aux_k"]) == \
        ("hopper", 4, 1.0, "N", {}, 16)
    assert L["reference"] == {"J_random": J, "delta": DELTA} and L["analysis"]["equivalence_margin"] == DELTA
    np_pre = read_json(LR.NP_PREREG)
    assert L["analysis"]["large_effect_margin"] == 2 * DELTA == np_pre["endpoints"]["equivalence"]["hopper"]["large"]
    assert "large-effect" in L["readings"][4] and "113.0" in L["readings"][4]
    assert L["analysis"]["signflip"] == {"flips": 1_000_000, "seed": 12345, "two_sided": True}
    assert L["analysis"]["alpha"] == 0.05 and L["training_code_hash"] == "b3cf11b98b07e996"
    assert L["methods"] == {"off": "tis_gae", "on": "tis_gae_sc"}                 # YAML on / off keys survive
    assert "within one seed-SE" in L["selection"]["rule"]
    real = LR.CONFIGS / "experiment_matrix.yaml"
    if real.exists():                                                            # the generated-once file
        assert LR.load_lr_matrix(real) == M and LR.regeneration_diff(LR.load_lr_matrix(real)) == []
        assert (LR.CONFIGS / "pilot_resolutions.json").read_bytes() == LR.NP_RESOLUTIONS.read_bytes()


def test_init_once(tmp_path):
    roots = LR.LRRoots(tmp_path / "configs", tmp_path / "results")
    assert LR.init(roots, log=QUIET) == 0
    assert roots.resolutions.read_bytes() == LR.NP_RESOLUTIONS.read_bytes()
    before = roots.matrix.read_bytes()
    assert LR.init(roots, log=QUIET) == 2 and roots.matrix.read_bytes() == before      # refuses: generated once
    assert not roots.results.exists()
    roots2 = LR.LRRoots(tmp_path / "c2", tmp_path / "r2")
    roots2.configs.mkdir()
    roots2.resolutions.write_text("{}")
    assert LR.init(roots2, log=QUIET) == 2 and not roots2.matrix.exists()            # foreign resolutions


def test_terminal_states_local():
    """TERMINAL decides failure counts, the worst-rank set and the interim label: it is defined in lr_followup.py
    (hashed at freeze), not read from sc_rl.followup.schedule (unhashed), and equals the executor's and Stage 1's."""
    from sc_rl.next_phase import analyze as NPA

    assert LR.TERMINAL == SCH.TERMINAL == NPA.TERMINAL
    src = (LR.PKG / "next_phase" / "lr_followup.py").read_text()
    assert "SCH.TERMINAL" not in src and "import TERMINAL" not in src
    assert "next_phase/lr_followup.py" in LR.ANALYSIS_CODE


def test_lr_tag():
    assert [LR.lr_tag(x) for x in (5e-4, 1e-3, 2e-3, 4e-3, 2.5e-3, 1e-2)] == ["5e-4", "1e-3", "2e-3", "4e-3",
                                                                                "2.5e-3", "1e-2"]
    for x in (5e-4, 1e-3, 2.5e-3, 3.25e-4):
        assert float(LR.lr_tag(x)) == x


# ----------------------------------------------------------------------------
# plans, eval seeds, Stage 1 identity, pairing
# ----------------------------------------------------------------------------


def test_pilot_plan(M, res):
    runs = LR.pilot_plan(M, res)
    assert len(runs) == 80 and len({r.spec.run_id for r in runs}) == 80
    want = {f"fu.pilot_stress.hopper.{m}.L4.c1.N.K16.lr{t}.s{s}" for m in ("tis_gae", "tis_gae_sc")
            for t in ("5e-4", "1e-3", "2e-3", "4e-3") for s in range(10)}
    assert {r.spec.run_id for r in runs} == want
    base = 700_000_000 + 1_000_000 * 1 + 500_000                                # hopper, tuning offset
    for r in runs:
        assert r.spec.block == r.budget_block == "pilot_stress" and r.spec.lag == 4 and r.nominal == 2_000_000
        assert r.spec.overrides == {"tis_cap": 1.0, "aux_k": 16, "actor_lr": r.extra["lr"],
                                    "eval": {"episodes": 10, "final_episodes": 20, "det_final_episodes": 5}}
        cfg = resolve_config(M, r.spec, res)
        assert cfg["tuning_eval_seeds"] is True and cfg["eval_env_seeds"][0] == base
        assert cfg["actor_lr"] == r.extra["lr"] and cfg["tis_cap"] == 1.0 and cfg["aux_k"] == 16
        assert cfg["sc"] == (r.extra["arm"] == "on") and cfg["nominal_steps"] == 2_000_000
        assert SCH.pair_key(r)[0] == "single"                                     # pilots are not paired
    assert [r.spec.seed for r in runs[:8]] == [0] * 8                            # seed-major order


def test_confirm_plan(M, res):
    runs = LR.confirm_plan(M, res, 2e-3, 1e-3)
    assert len(runs) == 400 and len({r.spec.run_id for r in runs}) == 400
    assert runs[0].spec.run_id == "fu.np_lr.hopper.tis_gae.L4.c1.N.K16.lr2e-3.s500"
    assert runs[1].spec.run_id == "fu.np_lr.hopper.tis_gae_sc.L4.c1.N.K16.lr1e-3.s500"
    assert runs[-1].spec.run_id == "fu.np_lr.hopper.tis_gae_sc.L4.c1.N.K16.lr1e-3.s699"
    for i in range(0, 400, 2):
        off, on = runs[i], runs[i + 1]
        assert off.spec.seed == on.spec.seed == 500 + i // 2
        assert (off.extra["arm"], on.extra["arm"]) == ("off", "on")
        assert off.spec.overrides == {"tis_cap": 1.0, "aux_k": 16, "actor_lr": 2e-3}
        assert on.spec.overrides == {"tis_cap": 1.0, "aux_k": 16, "actor_lr": 1e-3}
    base = 700_000_000 + 1_000_000 * 1                                         # confirmatory: no tuning offset
    for r in runs[:4]:
        cfg = resolve_config(M, r.spec, res)
        assert r.spec.block == r.budget_block == "np_lr" and r.spec.nominal_steps is None
        assert cfg["tuning_eval_seeds"] is False and cfg["eval_env_seeds"][0] == base
        assert cfg["eval"] == M["tasks"]["hopper"]["eval"] and cfg["nominal_steps"] == 2_000_000
    p = LR.pilot_plan(M, res)
    assert not set(resolve_config(M, p[0].spec, res)["eval_env_seeds"]) & set(cfg["eval_env_seeds"])


def test_stage1_identity(M, res):
    """The SC-off / SC-on confirm run at lr 1e-3 resolves to exactly the Stage 1 np_B (1, N) config: same config
    hash as the frozen NP manifest row at the same seed, no differing key; other lrs differ in actor_lr only, the
    lr pilot in the eval keys only."""
    ident = LR.stage1_identity(M, res)
    assert ident["ok"], ident["problems"]
    rows = {r["run_id"]: r for r in read_json(LR.NP_CONFIGS / "run_manifest.json")["runs"]}
    for arm, m in (("off", "tis_gae"), ("on", "tis_gae_sc")):
        a = ident["arms"][arm]
        assert a["same_config_hash"] and a["differing_keys"] == [] and a["recomputed_stage1_hash_ok"]
        assert set(a["pilot_differing_keys"]) <= set(LR.PILOT_EVAL_KEYS)
        assert all(v == ["actor_lr"] for v in a["other_lr_differing_keys"].values())
        assert a["confirm_seed_differing_keys"] == {"500": [], "699": []}
        for s in (300, 377, 499):                                                # every Stage 1 seed in the cell
            r = LR.plan_one(M, res, arm, 1e-3, s, False)
            assert r.config_hash == rows[f"fu.np_B.hopper.{m}.L4.c1.N.K16.s{s}"]["config_hash"]
    bad = copy.deepcopy(M)
    bad["defaults"]["critic_lr"] = 3e-4
    b = LR.stage1_identity(bad, res)
    assert not b["ok"] and all("critic_lr" in v["differing_keys"] for v in b["arms"].values())


def test_pairing(M, res):
    runs = LR.confirm_plan(M, res, 2e-3, 1e-3)
    assert {len(g) for g in LR.groups_of(runs, SCH.pair_key)} == {1}             # overrides differ: no pairs
    orig = SCH.pair_key
    with LR.lr_pairing() as key:
        assert SCH.execute.__globals__["pair_key"] is key
        g = LR.groups_of(runs, SCH.pair_key)
        assert len(g) == 200 and all([x.extra["arm"] for x in grp] == ["off", "on"] and
                                     grp[0].spec.seed == grp[1].spec.seed for grp in g)
        assert all(len(x) == 1 for x in LR.groups_of(LR.pilot_plan(M, res), key))
    assert SCH.pair_key is orig and SCH.execute.__globals__["pair_key"] is orig
    same = LR.confirm_plan(M, res, 1e-3, 1e-3)
    assert {len(g) for g in LR.groups_of(same, SCH.pair_key)} == {2}


def test_pairing_admits_both(tmp_path, M, res, monkeypatch):
    """Through execute itself (fake children): with lr_pairing the two arms of a seed are admitted together."""
    runs = LR.confirm_plan(M, res, 2e-3, 1e-3)[:4]
    seen = []

    class P:
        def poll(self):
            return 0

    def fake_launch(run, results, configs_dir, extra, runner=None):
        write_json(Path(results) / "runs" / run.spec.run_id / "status.json", {"state": "complete"})
        seen.append(run.spec.run_id)
        return P()

    checks = []
    real = SCH.check_budget

    def spy(matrix, results, cands, inflight):
        checks.append([c.spec.run_id for c in (cands if isinstance(cands, list) else [cands])])
        return real(matrix, results, cands, inflight)

    monkeypatch.setattr(SCH, "launch", fake_launch)
    monkeypatch.setattr(SCH, "check_budget", spy)
    with LR.lr_pairing():
        out = SCH.execute(runs, M, tmp_path / "r", tmp_path / "c", {}, max_jobs=1, log=QUIET, poll=0.0, runner=None)
    assert seen == [r.spec.run_id for r in runs] and len(out["launched"]) == 4
    assert checks == [[runs[0].spec.run_id, runs[1].spec.run_id], [runs[2].spec.run_id, runs[3].spec.run_id]]


# ----------------------------------------------------------------------------
# selection rule
# ----------------------------------------------------------------------------


def _row(vals, states=None):
    states = states or {}
    return LR.lr_row({s: (v, states.get(s, "complete")) for s, v in enumerate(vals)}, J)


def test_selection_rule():
    t = {5e-4: _row([100, 110, 120]), 1e-3: _row([300, 310, 320]), 2e-3: _row([200, 210, 220])}
    c = LR.choose(t)
    assert c["best_lr"] == 1e-3 and c["chosen"] == 1e-3 and c["ties"] == [1e-3]
    assert t[1e-3]["se"] == pytest.approx(10 / math.sqrt(3)) and t[1e-3]["sd"] == pytest.approx(10)
    # 5e-4 within one SE of the best (4e-3): the smallest tied lr wins, not the best
    t = {5e-4: _row([395, 400, 405]), 1e-3: _row([0, 0, 0]), 4e-3: _row([380, 400, 420, 410])}
    c = LR.choose(t)
    se = t[4e-3]["se"]
    assert c["best_lr"] == 4e-3 and t[5e-4]["mean"] >= t[4e-3]["mean"] - se and c["chosen"] == 5e-4
    assert c["ties"] == [5e-4, 4e-3] and c["tie_threshold"] == pytest.approx(t[4e-3]["mean"] - se)
    # just outside one SE: not tied
    t = {5e-4: _row([400 - 2 * 6.0]), 1e-3: _row([390, 400, 410])}
    assert LR.choose(t)["chosen"] == 1e-3
    # failures count as J_random (numerical failure, error, complete with non-finite AUC) and are counted
    r = _row([500, 500, float("nan"), 0.0, 500], {1: "numerical_failure", 2: "complete", 3: "error"})
    assert r["n"] == 5 and r["n_failed"] == 3 and r["auc_by_seed"][1] == J == r["auc_by_seed"][2] == r["auc_by_seed"][3]
    assert r["mean"] == pytest.approx((1000 + 3 * J) / 5) and r["mean_complete_only"] == 500 and r["n_complete"] == 2
    assert r["failed"] == {1: "numerical_failure", 2: "complete, non-finite AUC", 3: "error"}
    # a high-AUC lr whose failures pull its mean down loses to a stable lr
    t = {1e-3: _row([300] * 10), 4e-3: _row([600] * 5 + [0] * 5, {i: "numerical_failure" for i in range(5, 10)})}
    assert t[4e-3]["mean"] == pytest.approx((3000 + 5 * J) / 10) and LR.choose(t)["chosen"] == 1e-3
    # exact tie of the means -> the smaller lr; a single seed (SE undefined) ties nothing but the best
    assert LR.choose({1e-3: _row([5.0, 7.0]), 2e-3: _row([6.0, 6.0])})["chosen"] == 1e-3
    assert LR.choose({1e-3: _row([5.0]), 2e-3: _row([6.0])})["chosen"] == 2e-3


# ----------------------------------------------------------------------------
# synthetic run files
# ----------------------------------------------------------------------------


def _fake(results: Path, r, y: float, state: str = "complete", code_hash: str | None = None,
          config_hash: str | None = None, spike: float = 0.0) -> None:
    """Evals at 0 (y), N/2 (interval, y + spike), N (final, y): AUC = y + spike / 2."""
    spec = r.spec.to_dict() if hasattr(r, "spec") else r["spec"]
    rid = spec["run_id"]
    N = 2_000_000
    d = results / "runs" / rid
    write_json(d / "manifest.json", {"run": spec, "config": {"nominal_steps": N},
                                     "config_hash": config_hash or (r.config_hash if hasattr(r, "spec") else r["config_hash"]),
                                     "code_hash": code_hash or followup_code_hash()})
    write_json(d / "status.json", {"state": state})
    ev = [{"tag": "step0", "env_steps": 0, "learner": {"undisc_return": y, "disc_return": y / 2}},
          {"tag": "interval", "env_steps": N // 2, "learner": {"undisc_return": y + spike, "disc_return": y / 2}},
          {"tag": "final", "env_steps": N, "learner": {"undisc_return": y, "disc_return": y / 2},
           "deterministic": {"undisc_return": y + 1}}]
    (d / "eval.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))


PILOT_MEANS = {"off": {5e-4: 500.0, 1e-3: 700.0, 2e-3: 900.0, 4e-3: 880.0},
               "on": {5e-4: 950.0, 1e-3: 1000.0, 2e-3: 600.0, 4e-3: 300.0}}


def _root(tmp_path, M, edit=None) -> LR.LRRoots:
    roots = LR.LRRoots(tmp_path / "configs", tmp_path / "results")
    roots.configs.mkdir(parents=True)
    m = copy.deepcopy(M)
    if edit:
        edit(m)
    roots.matrix.write_text(LR.matrix_text(m))
    shutil.copyfile(LR.NP_RESOLUTIONS, roots.resolutions)
    shutil.copyfile(LR.CONFIGS / "LR_DESIGN.md", roots.design)
    return roots


def _fake_pilots(roots, M, res, skip=(), means=None):
    rng = np.random.default_rng(1)
    means = means or PILOT_MEANS
    for r in LR.pilot_plan(M, res):
        if r.spec.run_id in skip:
            continue
        _fake(roots.results, r, means[r.extra["arm"]][r.extra["lr"]] + float(rng.normal(0, 5)))


def test_auc_same_as_gates(tmp_path, M, res):
    from sc_rl.followup.analysis import load, summarize
    from sc_rl.next_phase.gates import auc_of

    r = LR.pilot_plan(M, res)[0]
    _fake(tmp_path, r, 123.0, spike=40.0)
    a = summarize(load(tmp_path / "runs" / r.spec.run_id))["undisc_auc"]
    assert a == auc_of(tmp_path, r.spec.run_id) == pytest.approx(143.0)


def test_select_freeze_verify_tamper(tmp_path, M, res):
    roots = _root(tmp_path, M)
    M2 = LR.load_lr_matrix(roots.matrix)
    pil = LR.pilot_plan(M2, res)
    _fake_pilots(roots, M2, res, skip={pil[5].spec.run_id})
    assert LR.select(M2, roots, res, log=QUIET) == 2 and not roots.selection.exists()     # one pilot not started
    _fake(roots.results, pil[5], 700.0, code_hash="0" * 16)
    assert LR.select(M2, roots, res, log=QUIET) == 2                                    # other training code
    _fake(roots.results, pil[5], 700.0, config_hash="f" * 64)
    assert LR.select(M2, roots, res, log=QUIET) == 2                                    # other config
    _fake(roots.results, pil[5], 700.0, state="error")
    assert LR.select(M2, roots, res, log=QUIET) == 2                                    # error: retry it first
    assert LR.select(M2, roots, res, errors_as_failures=True, log=QUIET) == 0
    assert read_json(roots.selection)["errors_as_failures"] is True
    _fake(roots.results, pil[5], PILOT_MEANS[pil[5].extra["arm"]][pil[5].extra["lr"]])
    assert LR.select(M2, roots, res, log=QUIET) == 0
    sel = read_json(roots.selection)
    assert sel["lr_off"] == 2e-3 and sel["lr_on"] == 1e-3 and not sel["replication_of_F1"]
    t = sel["arms"]["off"]["table"]["2e-3"]
    assert t["n"] == 10 and t["n_failed"] == 0 and set(t) >= {"mean", "sd", "se", "auc_by_seed", "failed"}
    assert sel["arms"]["on"]["ties"] == ["1e-3"] and sel["arms"]["off"]["chosen"] == "2e-3"
    # a hand-edited selection is caught by the recomputation at freeze
    good = roots.selection.read_bytes()
    bad = json.loads(good)
    bad["lr_off"] = 4e-3
    roots.selection.write_text(json.dumps(bad))
    assert LR.freeze(M2, roots, res, log=QUIET) == 2 and not LR.is_frozen(roots)
    roots.selection.write_bytes(good)
    assert LR.freeze(M2, roots, res, log=QUIET) == 0
    assert LR.verify(roots) == []
    pre, man = read_json(roots.prereg), read_json(roots.manifest)
    assert pre["lr_off"] == 2e-3 and pre["lr_on"] == 1e-3 and pre["seeds"]["confirm"] == list(range(500, 700))
    assert pre["arms"] == {"off": {"method": "tis_gae", "actor_lr": 2e-3}, "on": {"method": "tis_gae_sc", "actor_lr": 1e-3}}
    assert pre["analysis"]["flips"] == 1_000_000 and pre["analysis"]["signflip_seed"] == 12345
    assert pre["analysis"]["alpha"] == 0.05 and pre["reference"]["delta"] == DELTA
    assert pre["analysis"]["large_effect_margin"] == 2 * DELTA and "large_effect" in pre["endpoints"]
    assert pre["code_hash"] == followup_code_hash() == pre["required_code_hash"]
    assert set(pre["files"]) == {"LR_DESIGN.md", "experiment_matrix.yaml", "pilot_resolutions.json", "selection.json"}
    assert pre["files"]["LR_DESIGN.md"]["sha256"] == sha256_file(LR.CONFIGS / "LR_DESIGN.md")
    assert set(pre["analysis_code"]) == set(LR.ANALYSIS_CODE) and pre["stage1_identity"]["ok"]
    assert pre["selection"]["arms"]["off"]["chosen"] == "2e-3"
    assert man["n_runs"] == 400 and pre["run_manifest_sha256_of_content"] == sha256_obj(man)
    for n in pre["files"]:
        assert (roots.copies / n).read_bytes() == (roots.configs / n).read_bytes()
    for f in (roots.prereg, roots.manifest):
        assert f.with_suffix(".sha256").read_text().split()[0] == sha256_file(f)
    assert {r["run_id"] for r in man["runs"]} == {r.spec.run_id for r in LR.confirm_plan(M2, res, 2e-3, 1e-3)}
    # after the freeze: pilot / select refuse, refreeze needs --force and no started confirm run
    RL = _run_lr()
    common = ["--configs-root", str(roots.configs), "--results-root", str(roots.results)]
    assert RL.main(["pilot", "--dry-run", *common]) == 2 and RL.main(["pilot", *common]) == 2
    assert RL.main(["select", *common]) == 2 and LR.select(M2, roots, res, log=QUIET) == 2
    assert RL.main(["confirm", "--dry-run", *common]) == 0
    assert LR.freeze(M2, roots, res, log=QUIET) == 2
    assert LR.freeze(M2, roots, res, force=True, log=QUIET) == 0 and LR.verify(roots) == []
    write_json(roots.results / "runs" / man["runs"][0]["run_id"] / "status.json", {"state": "running"})
    assert LR.freeze(M2, roots, res, force=True, log=QUIET) == 2
    # tamper: matrix, selection, manifest, prereg
    mb = roots.matrix.read_bytes()
    roots.matrix.write_bytes(mb + b"\n# edit\n")
    e = LR.verify(roots)
    assert len(e) == 1 and "experiment_matrix.yaml changed since freeze" in e[0] and "copy them back" in e[0]
    assert RL.main(["confirm", "--dry-run", *common]) == 2
    shutil.copyfile(roots.copies / "experiment_matrix.yaml", roots.matrix)
    assert LR.verify(roots) == []
    sb = roots.selection.read_bytes()
    roots.selection.write_bytes(sb.replace(b'"lr_on"', b'"lr_on" ', 1))
    assert any("selection.json changed" in x for x in LR.verify(roots))
    roots.selection.write_bytes(sb)
    manb = roots.manifest.read_bytes()
    roots.manifest.write_bytes(manb.replace(b"np_lr", b"np_lx", 1))
    assert any("sidecar" in x for x in LR.verify(roots))
    roots.manifest.write_bytes(manb)
    assert LR.verify(roots) == []


def test_freeze_refuses_without_identity(tmp_path, M, res):
    def edit(m):
        m["defaults"]["critic_epochs"] = 3
    roots = _root(tmp_path, M, edit)
    M2 = LR.load_lr_matrix(roots.matrix)
    _fake_pilots(roots, M2, res)
    assert LR.select(M2, roots, res, log=QUIET) == 0
    assert LR.freeze(M2, roots, res, log=QUIET) == 2 and not LR.is_frozen(roots)
    assert LR.freeze(M2, roots, res, skip_identity=True, log=QUIET) == 0
    pre = read_json(roots.prereg)
    assert pre["stage1_identity"]["waived"] and not pre["stage1_identity"]["ok"]
    probs, _ = LR.analysis_problems(roots)
    assert any("identity was waived" in p for p in probs)


# ----------------------------------------------------------------------------
# L1 analysis
# ----------------------------------------------------------------------------


def _frozen(tmp_path, M, res):
    def fewer(m):
        m["lr_followup"]["analysis"]["signflip"]["flips"] = 20000
        m["lr_followup"]["analysis"]["bootstrap"]["resamples"] = 2000
    roots = _root(tmp_path, M, fewer)
    M2 = LR.load_lr_matrix(roots.matrix)
    _fake_pilots(roots, M2, res)
    assert LR.select(M2, roots, res, log=QUIET) == 0
    assert LR.freeze(M2, roots, res, log=QUIET) == 0
    return roots, M2


def test_analysis_synthetic(tmp_path, M, res, monkeypatch):
    roots, M2 = _frozen(tmp_path, M, res)
    rows = read_json(roots.manifest)["runs"]
    by = {(r["lr"]["arm"], r["spec"]["seed"]): r for r in rows}
    rng = np.random.default_rng(0)
    d_true = {}
    for s in range(500, 700):
        base = float(rng.normal(900, 200))
        d_true[s] = 80.0 + float(rng.normal(0, 30))
        st_off = "numerical_failure" if s == 503 else "complete"
        st_on = "error" if s == 510 else "complete"
        _fake(roots.results, by[("off", s)], base, state=st_off)
        _fake(roots.results, by[("on", s)], base + d_true[s], state=st_on, spike=2000.0 if s % 10 == 0 else 0.0)
    RL = _run_lr()
    common = ["--configs-root", str(roots.configs), "--results-root", str(roots.results)]
    assert RL.main(["analyze", *common]) == 0
    out = read_json(roots.results / "analysis" / "lr_followup.json")
    assert out["as_preregistered"] and not out["interim"] and out["runs"] == {"frozen": 400, "terminal": 400}
    p = out["primary"]
    keep = [s for s in d_true if s not in (503, 510)]
    exp = [d_true[s] + (1000.0 if s % 10 == 0 else 0.0) for s in keep]          # spike adds 2000 / 2 to the AUC
    assert p["n"] == 198 and p["mean"] == pytest.approx(float(np.mean(exp)))
    assert p["counts"]["off"]["failed"] == 1 and p["counts"]["on"]["failed"] == 1
    assert p["counts"]["off"]["failed_states"] == {"numerical_failure": 1} and p["pairs_missing_or_failed"] == [503, 510]
    assert p["sign_flip"]["flips"] == 20000 and p["sign_flip"]["seed"] == 12345 and p["sign_flip"]["p"] < 0.001
    assert len(p["t_ci"]) == 2 and len(p["bootstrap_ci"]) == 2 and p["equiv_margin"] == DELTA
    assert p["large_margin"] == 2 * DELTA and "ci_inside_pm_large" in p and out["rules"]["large_effect_margin"] == 2 * DELTA
    assert out["reading"]["large_effect_excluded"] == p["ci_inside_pm_large"]
    assert out["reading"]["survives"] and not out["reading"]["harm"]
    assert out["reading"]["readings"] == ["SC's Hopper benefit survives per-arm lr tuning"]
    sens = out["sensitivity_worst_rank"]
    assert sens["n"] == 200 and sens["failed_a"] == 1 and sens["failed_b"] == 1   # a = on (error), b = off (num. failure)
    assert sens["sign_flip"]["p"] < 0.001
    for k in ("disc_auc", "final_return", "return_at_50pct", "det_final_return", "unstable_rate", "unstable_paired_diff"):
        assert k in out["secondary"]
    assert "sign_flip" not in out["secondary"]["final_return"]                    # CI only
    assert out["secondary"]["unstable_rate"]["on"]["rate"] > 0 and out["secondary"]["unstable_rate"]["off"]["rate"] == 0
    assert out["pilot"]["selection"]["arms"]["off"]["chosen"] == "2e-3"
    assert out["pilot"]["curves"]["off"]["2e-3"]["n_curves"] == 10
    assert out["primary"]["arm_means"]["off"]["actor_lr"] == 2e-3
    # the analysis code changed after the freeze: refused, unless --allow-deviation (then listed)
    h = LR.analysis_code_hashes()
    monkeypatch.setattr(LR, "analysis_code_hashes", lambda: {**h, "next_phase/stats.py": "0" * 64})
    assert RL.main(["analyze", *common]) == 2
    assert RL.main(["analyze", "--allow-deviation", *common]) == 0
    out = read_json(roots.results / "analysis" / "lr_followup.json")
    assert not out["as_preregistered"] and any("next_phase/stats.py" in x for x in out["deviations"])
    monkeypatch.undo()
    # a run on other training code is audit-invalid: excluded and a deviation
    _fake(roots.results, by[("off", 520)], 900.0, code_hash="0" * 16)
    assert RL.main(["analyze", *common]) == 2
    assert RL.main(["analyze", "--allow-deviation", *common]) == 0
    out = read_json(roots.results / "analysis" / "lr_followup.json")
    assert out["primary"]["n"] == 197 and out["primary"]["counts"]["off"]["audit_invalid"] == 1


def test_analysis_interim_and_equivalence(tmp_path, M, res):
    roots, M2 = _frozen(tmp_path, M, res)
    rows = read_json(roots.manifest)["runs"]
    by = {(r["lr"]["arm"], r["spec"]["seed"]): r for r in rows}
    rng = np.random.default_rng(3)
    for s in range(500, 560):
        base = float(rng.normal(900, 200))
        _fake(roots.results, by[("off", s)], base)
        _fake(roots.results, by[("on", s)], base + float(rng.normal(0, 10)))
    pre = read_json(roots.prereg)
    out = LR.analyze(roots, pre, [])
    assert out["interim"] and out["runs"]["terminal"] == 120 and out["primary"]["n"] == 60
    assert out["reading"]["equivalent"] and not out["reading"]["survives"]
    assert out["reading"]["readings"] == ["the benefit is equivalent to what lr tuning gives SC-off (SC is not "
                                          "needed when lr is tuned)"]


def test_reading_rules():
    def s(mean, p, lo, hi):
        return {"n": 200, "mean": mean, "t_ci": [lo, hi], "sign_flip": {"p": p}}
    R = lambda x, rep=False: LR.reading(x, 0.05, DELTA, rep)  # noqa: E731
    assert R(s(96, 1e-6, 66, 126))["readings"] == ["SC's Hopper benefit survives per-arm lr tuning"]
    assert R(s(-90, 1e-4, -120, -60))["readings"] == ["harm after tuning"]
    assert R(s(30, 0.2, -20, 80))["readings"] == ["inconclusive"]
    both = R(s(30, 0.01, 10, 50))                                                # significant and inside +-delta
    assert both["survives"] and both["equivalent"] and len(both["readings"]) == 2
    rep = R(s(96, 1e-6, 66, 126), True)
    assert rep["replication_of_F1"] and rep["readings"][0].startswith("replication of F1 on new seeds")
    L = lambda x, rep_: LR.reading(x, 0.05, DELTA, rep_, 2 * DELTA)  # noqa: E731
    r1 = L(s(96, 1e-6, 66, 126), True)                                          # CI [66, 126] not within +-113
    assert r1["large_effect_excluded"] is False and len(r1["readings"]) == 2
    assert r1["readings"][0].endswith("SC's Hopper benefit survives per-arm lr tuning")
    assert r1["readings"][1].startswith("replication of F1") and "large effect not excluded" in r1["readings"][1]
    r2 = L(s(60, 1e-4, 20, 100), True)
    assert r2["large_effect_excluded"] is True and "large effect excluded (CI within +-113.0" in r2["readings"][-1]
    r3 = L(s(60, 1e-4, 20, 100), False)                                         # not a replication: reported, not read
    assert r3["large_effect_excluded"] is True and r3["readings"] == ["SC's Hopper benefit survives per-arm lr tuning"]
    assert L({"n": 0}, True)["large_effect_excluded"] is None
    assert R({"n": 0})["readings"] == ["no complete pairs: nothing to read"]


def test_roots_guard(tmp_path):
    RL = _run_lr()
    assert RL.main(["status", "--configs-root", str(ROOT / "configs" / "next_phase")]) == 2
    assert RL.main(["status", "--results-root", str(ROOT / "results" / "next_phase" / "x")]) == 2
    assert RL.main(["status", "--configs-root", str(ROOT / "configs" / "followup")]) == 2


# ----------------------------------------------------------------------------
# pilot matrix check, budget-censored retries, waiver propagation, replication reading
# ----------------------------------------------------------------------------


def _fake_execute(calls):
    """Stands in for schedule.execute in run_lr.py: records what would be launched, launches nothing."""
    def fake(todo, M, results, configs, extra, max_jobs=2, log=print, runner=None, preflight=None):
        calls.append({"todo": [r.spec.run_id for r in todo], "extra": dict(extra),
                      "preflight": preflight() if preflight else None, "runner": runner})
        return {"launched": [], "finished": {}, "budget_censored": [], "orphans_watched": [], "stopped": None}
    return fake


def test_pilot_matrix_check(tmp_path, M, res, monkeypatch):
    c = LR.pilot_matrix_check(M, res)
    assert c["ok"] and c["stage1_identity_ok"] and c["regeneration_diff"] == [], c["problems"]
    g = copy.deepcopy(M)
    g["lr_followup"]["lr_grid"] = [1e-3, 2e-3, 4e-3]                              # keeps the identity, not the design
    c = LR.pilot_matrix_check(g, res)
    assert not c["ok"] and c["stage1_identity_ok"] and c["regeneration_diff"] == ["lr_followup.lr_grid"]
    b = copy.deepcopy(M)
    b["defaults"]["critic_lr"] = 3e-4
    c = LR.pilot_matrix_check(b, res)
    assert not c["ok"] and not c["stage1_identity_ok"] and "defaults.critic_lr" in c["regeneration_diff"]
    RL = _run_lr()
    calls = []
    monkeypatch.setattr(RL, "execute", _fake_execute(calls))
    good = _root(tmp_path / "good", M)
    cg = ["--configs-root", str(good.configs), "--results-root", str(good.results)]
    assert RL.main(["pilot", *cg]) == 0 and len(calls) == 1 and len(calls[0]["todo"]) == 80
    assert calls[0]["extra"] == {"frozen_code_hash": "b3cf11b98b07e996", "np_stage": "lr_pilot"}
    assert calls[0]["preflight"] is None and calls[0]["runner"] == "sc_rl.next_phase.runner"
    calls.clear()
    bad = _root(tmp_path / "bad", M, lambda m: m["defaults"].update(critic_lr=3e-4))
    cb = ["--configs-root", str(bad.configs), "--results-root", str(bad.results)]
    assert RL.main(["pilot", *cb]) == 2 and calls == [] and not (bad.results / "runs").exists()
    assert RL.main(["pilot", "--dry-run", *cb]) == 0 and calls == []             # a dry run only warns
    assert RL.main(["pilot", "--skip-stage1-identity", *cb]) == 0 and len(calls[0]["todo"]) == 80
    assert calls[0]["extra"]["matrix_check_waived"] is True                       # recorded in each pilot manifest


def test_retry_censored(tmp_path, M, res, monkeypatch):
    roots = _root(tmp_path, M)
    M2 = LR.load_lr_matrix(roots.matrix)
    pil = LR.pilot_plan(M2, res)
    cen = [r.spec.run_id for r in pil[:3]]
    _fake_pilots(roots, M2, res, skip=set(cen))
    for rid in cen:
        write_json(roots.results / "runs" / rid / "status.json", {"state": "budget_censored", "reason": "cap"})
    sel, errs = LR.compute_selection(M2, roots, res)
    assert len(errs) == 3 and all("budget_censored" in e and "--retry-censored" in e for e in errs)
    assert LR.select(M2, roots, res, errors_as_failures=True, log=QUIET) == 2     # a censored pilot never ran
    RL = _run_lr()
    calls = []
    monkeypatch.setattr(RL, "execute", _fake_execute(calls))
    common = ["--configs-root", str(roots.configs), "--results-root", str(roots.results)]
    assert RL.main(["pilot", *common]) == 0 and calls == []                       # nothing to launch without the flag
    write_json(roots.results / "runs" / cen[2] / "resources" / "session_0.json", {"t": 0})   # this one had started
    assert RL.main(["pilot", "--retry-censored", *common]) == 0 and calls[0]["todo"] == cen[:2]
    for r in pil[:3]:
        _fake(roots.results, r, PILOT_MEANS[r.extra["arm"]][r.extra["lr"]])
    assert LR.select(M2, roots, res, log=QUIET) == 0 and LR.freeze(M2, roots, res, log=QUIET) == 0
    rows = read_json(roots.manifest)["runs"]
    for r in rows[:2]:                                                            # a censored confirm pair
        write_json(roots.results / "runs" / r["run_id"] / "status.json", {"state": "budget_censored"})
    calls.clear()
    assert RL.main(["confirm", *common]) == 0 and len(calls[0]["todo"]) == 398
    assert RL.main(["confirm", "--retry-censored", *common]) == 0 and len(calls[1]["todo"]) == 400
    assert calls[1]["todo"][:2] == [rows[0]["run_id"], rows[1]["run_id"]] and calls[1]["preflight"] is None


def test_waived_pilot_needs_waived_freeze(tmp_path, M, res):
    roots = _root(tmp_path, M)
    M2 = LR.load_lr_matrix(roots.matrix)
    _fake_pilots(roots, M2, res)
    rid = LR.pilot_plan(M2, res)[7].spec.run_id
    mf = roots.results / "runs" / rid / "manifest.json"
    write_json(mf, {**read_json(mf), "matrix_check_waived": True})
    assert LR.select(M2, roots, res, log=QUIET) == 0
    assert read_json(roots.selection)["pilot_runs"][rid]["matrix_check_waived"] is True
    assert LR.freeze(M2, roots, res, log=QUIET) == 2 and not LR.is_frozen(roots)
    assert LR.freeze(M2, roots, res, skip_identity=True, log=QUIET) == 0
    si = read_json(roots.prereg)["stage1_identity"]
    assert si["ok"] and si["waived"] and si["pilot_matrix_check_waived"] == 1
    probs, _ = LR.analysis_problems(roots)
    assert any("identity was waived" in p and "matrix check waived" in p for p in probs)


def test_analysis_replication_reading(tmp_path, M, res):
    """Both arms choose 1e-3: L1 is read as a replication of F1, with F1's Hopper large-effect rule."""
    def fewer(m):
        m["lr_followup"]["analysis"]["signflip"]["flips"] = 20000
        m["lr_followup"]["analysis"]["bootstrap"]["resamples"] = 2000
    roots = _root(tmp_path, M, fewer)
    M2 = LR.load_lr_matrix(roots.matrix)
    means = {a: {5e-4: 500.0, 1e-3: 1000.0, 2e-3: 600.0, 4e-3: 300.0} for a in ("off", "on")}
    _fake_pilots(roots, M2, res, means=means)
    assert LR.select(M2, roots, res, log=QUIET) == 0 and LR.freeze(M2, roots, res, log=QUIET) == 0
    pre = read_json(roots.prereg)
    assert pre["replication_of_F1"] and pre["lr_off"] == pre["lr_on"] == 1e-3
    by = {(r["lr"]["arm"], r["spec"]["seed"]): r for r in read_json(roots.manifest)["runs"]}
    rng = np.random.default_rng(5)
    for s in range(500, 700):
        base = float(rng.normal(900, 200))
        _fake(roots.results, by[("off", s)], base)
        _fake(roots.results, by[("on", s)], base + 96.0 + float(rng.normal(0, 40)))
    out = LR.analyze(roots, pre, [])
    p, rd = out["primary"], out["reading"]
    assert -2 * DELTA < p["t_ci"][0] < p["t_ci"][1] < 2 * DELTA and p["ci_inside_pm_large"] is True
    assert rd["survives"] and rd["large_effect_excluded"] is True and not rd["equivalent"]
    assert all(x.startswith("replication of F1 on new seeds") for x in rd["readings"]) and len(rd["readings"]) == 2
    assert rd["readings"][0].endswith("SC's Hopper benefit survives per-arm lr tuning")
    assert "large effect excluded (CI within +-113.0 = +-2 delta)" in rd["readings"][1]
