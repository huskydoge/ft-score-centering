"""Fast checks of the consolidated control evidence (scripts/consolidate/control_evidence.py).

They read results/consolidated/control_cells.json (produced by the script) and exercise the script's small pure
helpers; nothing here loads run directories.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "consolidated" / "control_cells.json"
SCRIPT = ROOT / "scripts" / "consolidate" / "control_evidence.py"
LABELS = {"C", "D", "P", "E", "PH"}
RETURN_UNIT = ("undisc_auc", "final_return", "det_final_return", "return_at_50pct")
ENDPOINTS = RETURN_UNIT + ("disc_auc",)


@pytest.fixture(scope="module")
def res() -> dict:
    if not OUT.exists():
        pytest.skip("run scripts/consolidate/control_evidence.py first")
    return json.loads(OUT.read_text())


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("control_evidence", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


# ------------------------------------------------------------------------------------------- pure helpers
def test_helpers(mod):
    assert mod.pct(56.5, 1130.0) == pytest.approx(5.0)
    assert mod.score(15.53 + 113.0, 15.53, 1130.0) == pytest.approx(10.0)
    assert math.isnan(mod.pct(float("nan"), 10.0))
    assert mod.direction([1.0, 2.0]) == "+" and mod.direction([-2.0, -1.0]) == "-"
    assert mod.direction([-1.0, 1.0]) == "0" and mod.direction([None, 1.0]) == "?"
    rng = np.random.default_rng(0)
    a, b = rng.normal(1, 1, 50), rng.normal(0, 2, 80)
    w = mod.welch(a, b)
    from scipy import stats
    t = stats.ttest_ind(a, b, equal_var=False)
    ci = t.confidence_interval(0.95)
    assert w["diff"] == pytest.approx(a.mean() - b.mean())
    assert w["ci"][0] == pytest.approx(ci.low) and w["ci"][1] == pytest.approx(ci.high)
    assert mod.clean({1: float("nan"), "x": (np.float64(2.0),)}) == {"1": None, "x": [2.0]}


# --------------------------------------------------------------------------------------------- constants
def test_constants(res):
    C = res["constants"]
    fresh = json.loads((ROOT / "configs/followup/fresh_gate.json").read_text())["tasks"]
    pre = json.loads((ROOT / "configs/next_phase/preregistration.json").read_text())["reference"]
    for task, approx_G in (("lunar", 359.8), ("hopper", 1130.2)):
        c = C[task]
        assert c["J_random"] == pre[task]["J_random"] and c["delta"] == pre[task]["delta"]
        assert c["ppo_median_auc"] == fresh[task]["median_ppo_auc"]
        assert close(c["G_task"], c["ppo_median_auc"] - c["J_random"])
        assert close(c["G_task"], 20 * c["delta"], 1e-12)
        assert abs(c["G_task"] - approx_G) < 0.1
    assert all(v["matches_frozen"] for v in C["analysis_code"].values())


# ------------------------------------------------------------------------------------------ normalisation
def test_normalisation_arithmetic(res):
    C = res["constants"]
    for c in res["cells"]:
        G, J = C[c["task"]]["G_task"], C[c["task"]]["J_random"]
        for ep in ENDPOINTS:
            e = c["endpoints"][ep]
            if ep in RETURN_UNIT:
                assert close(e["pct"]["mean"], 100 * e["paired"]["mean"] / G)
                for k in ("t_ci", "bootstrap_ci"):
                    assert all(close(p, 100 * x / G) for p, x in zip(e["pct"][k], e["paired"][k]))
                for arm in ("off", "on"):
                    assert close(e["arms"][arm]["norm_score"], 100 * (e["arms"][arm]["mean"] - J) / G)
                # paired mean equals the difference of the paired arm means
                assert close(e["paired"]["mean"], e["arms"]["on"]["mean"] - e["arms"]["off"]["mean"], 1e-9)
            else:
                assert "pct" not in e and "norm_score" not in e["arms"]["off"]
    for k in res["contrasts"]:
        G = C[k["task"]]["G_task"]
        assert close(k["d_pct"], 100 * k["d"] / G)
        assert all(close(p, 100 * x / G) for p, x in zip(k["ci_pct"], k["ci"]))


# ------------------------------------------------------------------------------------------------ labels
def test_label_coverage(res):
    for c in res["cells"]:
        assert c["label"] in LABELS and c["label_basis"]["why"] and c["label_basis"]["source"]
        assert c["label"] == c["endpoints"]["undisc_auc"]["label"]
        for ep in ENDPOINTS:
            e = c["endpoints"][ep]
            assert e["label"] in LABELS and e["label_basis"]["why"] and e["label_basis"]["source"], (c["id"], ep)
            assert e["arm_label"] in LABELS and e["arm_label_basis"]["source"], (c["id"], ep)
        assert c["instability"]["label"] in LABELS and c["instability"]["label_basis"]["source"]
    for k in res["contrasts"]:
        assert k["label"] in LABELS and k["label_basis"]["source"], k["id"]
        for ep, e in k.get("endpoints", {}).items():
            assert e["label"] in LABELS, (k["id"], ep)


def test_label_rules(res):
    cells = {c["id"]: c for c in res["cells"]}
    for c in cells.values():
        g = c["group"]
        auc = c["endpoints"]["undisc_auc"]["label"]
        sec = {c["endpoints"][ep]["label"] for ep in ENDPOINTS[1:]} | {c["instability"]["label"]}
        if g == "stage1":
            if c["critic"] == "Z" and c["cap"] == 1:
                assert auc == "E" and sec == {"E"}
            else:
                assert auc == "C" and sec == {"D"} and c["holm"]["verified"]
        elif g == "lr_confirm":
            assert auc == "P" and sec == {"P"}
        elif g == "x3a":
            assert auc == "E" and sec == {"E"}
        elif g == "x1":
            assert auc == "E"
        elif g == "hopper_sweep":
            arm_auc = c["endpoints"]["undisc_auc"]["arm_label"]
            # frozen lr-pilot grid: pre-registered descriptive [P]; X2's 2.5e-4: [E]
            assert auc == "PH" and arm_auc == ("E" if c["lr"]["off"] == 2.5e-4 else "P"), c["id"]
            assert {c["endpoints"][ep]["arm_label"] for ep in ENDPOINTS[1:]} == {"PH"}
        elif g == "lunar_sweep":
            assert auc == "E" and c["instability"]["label"] == "PH"
    # 13 Stage 1 simple effects (11 confirmatory + 2 Z), 2 F1 members, 9 F3 members
    s1 = [c for c in cells.values() if c["group"] == "stage1"]
    assert len(s1) == 13 and sum(c["label"] == "C" for c in s1) == 11
    assert sorted(c["holm"]["family"] for c in s1 if "holm" in c) == ["F1"] * 2 + ["F3"] * 9
    assert sum(c["group"] == "hopper_sweep" for c in cells.values()) == 5
    assert sum(c["group"] == "lunar_sweep" for c in cells.values()) == 5
    f2 = [k for k in res["contrasts"] if k["kind"] == "F2_interaction"]
    assert len(f2) == 4 and all(k["label"] == "C" and k["holm"]["verified"] for k in f2)
    assert all(k["id"].startswith("F2: ") for k in f2)
    f2x = [k for k in res["contrasts"] if k["kind"] == "F2_excluded_interaction"]
    assert len(f2x) == 2 and all(k["label"] == "E" and k["id"].startswith("F2-excluded: ") and "holm" not in k
                                 for k in f2x)
    assert not any(k["id"].startswith("F2: ") and k["label"] != "C" for k in res["contrasts"])


def test_holm_families_registry(res):
    pre = json.loads((ROOT / "configs/next_phase/preregistration.json").read_text())["families"]
    H = res["holm_families"]
    assert set(H) == {"F1", "F2", "F3"}
    assert H["F1"]["holm_size"] == 2 and H["F2"]["holm_size"] == 4 and H["F3"]["holm_size"] == 9
    for f in ("F1", "F2", "F3"):
        assert H[f]["holm_size"] == len(H[f]["members"]) == pre[f]["holm_size"]
    assert H["F2"]["members"] == [f"d({e['a']}) - d({e['b']})" for e in pre["F2"]["members"]]
    assert [x["id"] for x in H["F2"]["excluded"]] == [f"d({e['a']}) - d({e['b']})" for e in pre["F2"]["excluded"]]
    cons = {k["id"]: k for k in res["contrasts"]}
    for m in H["F2"]["members"]:
        assert cons[f"F2: {m}"]["holm"]["holm_size"] == 4


def test_practical_exploratory_tag(res):
    prac = [k for k in res["contrasts"] if k["kind"] == "practical"]
    assert len(prac) == 8 and all(k["label"] == "D" for k in prac)
    z = [k for k in prac if k["uses_exploratory_cell"]]
    assert len(z) == 2 and all(".c1.Z[on]" in k["id"] and k["note"] for k in z)
    assert all(not k["note"] for k in prac if not k["uses_exploratory_cell"])
    md = (ROOT / "results/consolidated/control_tables.md").read_text()
    for k in z:
        line = next(l for l in md.splitlines() if k["id"] in l)
        assert "exploratory (Z) cell" in line


def test_best_in_sweep_labels_and_frozen_selection(res):
    sel = json.loads((ROOT / "configs/next_phase_lr/selection.json").read_text())["arms"]
    H, Lu = res["lr_tables"]["hopper"], res["lr_tables"]["lunar"]
    for arm in ("off", "on"):
        b = H["best_in_sweep"][f"{arm}|undisc_auc"]
        assert b["label"] == "P" and b["grid"] == [5e-4, 1e-3, 2e-3, 4e-3]
        assert b["best_lr"] == float(sel[arm]["best_lr"])
        assert b["within_1se_of_best"] == sorted(float(x) for x in sel[arm]["ties"])
        assert b["chosen_by_frozen_rule"] == float(sel[arm]["chosen_lr"])
        assert b["same_best_and_ties_on_full_sweep_incl_X2"]
        assert H["frozen_selection"]["arms"][arm]["matches"]
        for k in ("final_return", "det_final_return"):
            assert H["best_in_sweep"][f"{arm}|{k}"]["label"] == "PH"
        for k in ("undisc_auc", "final_return", "det_final_return"):
            assert Lu["best_in_sweep"][f"{arm}|{k}"]["label"] == "PH"
    assert H["frozen_selection"]["arms"]["on"]["recomputed_chosen_lr"] == 1e-3
    assert H["best_in_sweep"]["on|undisc_auc"]["best_lr"] == 2e-3
    assert H["best_in_sweep"]["on|undisc_auc"]["within_1se_of_best"] == [1e-3, 2e-3]
    row = next(r for r in H["sweep_rows"] if r["lr"] == 1e-3)
    assert "on: lr* chosen by frozen rule [P]" in row["best_marks"]
    assert "frozen_selection" not in Lu


# ----------------------------------------------------------------------------------------------- counts
def test_pairs_planned_or_failures_listed(res):
    for c in res["cells"]:
        planned = c["seeds"]["n_planned"]
        assert c["seeds"]["last"] - c["seeds"]["first"] + 1 == planned
        if c["n_pairs"] != planned:
            assert len(c["pairs_missing_or_failed"]) == planned - c["n_pairs"], c["id"]
            listed = sum(len(c["arm_counts"][a]["failed_terminal"]) + len(c["arm_counts"][a]["unfinished_or_missing"])
                         + len(c["arm_counts"][a]["audit_invalid"]) for a in ("off", "on"))
            assert listed > 0, c["id"]
        for ep in ENDPOINTS:
            assert c["endpoints"][ep]["paired"]["n"] == c["endpoints"][ep]["n_pairs"]
    expect = {"lr.hopper.tis_gae.L4.c1.N.off5e-4.on1e-3": 200, "x1.hopper.tis_gae.L4.c1.Nplus": 100,
              "x3a.hopper.tis_gae.L4.c1.N.lr5e-4": 200, "np.hopper.tis_gae.L4.c1.N": 200,
              "np.lunar.tis_gae.L16.c1.N": 80, "np.hopper.tis_gae.L16.c2.N": 30}
    cells = {c["id"]: c for c in res["cells"]}
    for k, n in expect.items():
        assert cells[k]["seeds"]["n_planned"] == n
    assert {c["eval_set"] for c in res["cells"] if c["group"] in ("hopper_sweep", "lunar_sweep")} == {"tuning"}
    assert {c["eval_set"] for c in res["cells"] if c["group"] not in ("hopper_sweep", "lunar_sweep")} == {"confirm"}


# ------------------------------------------------------------------------------------------- cross-check
def test_crosscheck_clean(res):
    cs = res["crosscheck_summary"]
    assert cs["n_compared"] > 1000
    srcs = set(cs["by_source"])
    for s in ("stage1.json", "lr_followup.json", "x1.json", "x3.json", "hopper_lr_paired.json", "x2_lr_table.json"):
        assert any(x.endswith(s) for x in srcs), s
    assert cs["n_unexplained"] == 0
    assert all(m["explanation"] for m in res["crosscheck_mismatches"])
    assert len(res["crosscheck_mismatches"]) == sum(not r["ok"] for r in res["crosscheck"])


def test_speed_vs_final_consistent(res):
    cells = {c["id"]: c for c in res["cells"]}
    for s in res["speed_vs_final"]:
        c = cells[s["cell"]]
        # one label per component; the joint pattern rule is post hoc everywhere
        assert "label" not in s and s["label_auc"] == c["label"]
        assert s["labels"] == {"auc": c["endpoints"]["undisc_auc"]["label"],
                               "return_at_50pct": c["endpoints"]["return_at_50pct"]["label"],
                               "final": c["endpoints"]["final_return"]["label"],
                               "det_final": c["endpoints"]["det_final_return"]["label"], "pattern": "PH"}
        if c["group"] == "stage1" and c["label"] == "C":
            assert s["labels"]["auc"] == "C"
            assert {s["labels"][k] for k in ("final", "det_final", "return_at_50pct")} == {"D"}
        if c["group"] in ("x1", "lunar_sweep"):
            assert {s["labels"][k] for k in ("final", "det_final", "return_at_50pct")} == {"PH"}
        for k, ep in (("auc", "undisc_auc"), ("final", "final_return"), ("det_final", "det_final_return")):
            lo, hi = c["endpoints"][ep]["paired"]["t_ci"]
            assert s[k] == ("+" if lo > 0 else "-" if hi < 0 else "0")


# ------------------------------------------------------------------------------------------------------- X4
X4_TESTS = ("H1", "H2", "H3")
X4_EPS = ENDPOINTS + ("return_at_10pct",)


@pytest.fixture(scope="module")
def analyze_x4():
    spec = importlib.util.spec_from_file_location("analyze_x4", ROOT / "scripts" / "next_phase" / "analyze_x4.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_x4_holm_fixed_size(mod, analyze_x4):
    nan = float("nan")
    # a member without an evaluable test enters as p = 1; the family size stays 3
    h = mod.holm_fixed({"H1": 0.01, "H2": nan, "H3": 0.02})
    assert h == pytest.approx({"H1": 0.03, "H3": 0.04, "H2": 1.0})
    assert mod.holm_fixed({"H1": None, "H2": None, "H3": None}) == {"H1": 1.0, "H2": 1.0, "H3": 1.0}
    rng = np.random.default_rng(1)
    from sc_rl.next_phase import stats as ST
    for _ in range(200):
        p = {k: float(v) for k, v in zip(X4_TESTS, rng.uniform(0, 0.1, 3))}
        if rng.uniform() < 0.3:
            p[X4_TESTS[rng.integers(3)]] = nan
        assert mod.holm_fixed(p) == analyze_x4.holm_fixed(p)        # identical to the frozen analysis
        q = {k: (v if math.isfinite(v) else 1.0) for k, v in p.items()}
        assert mod.holm_fixed(p) == pytest.approx(ST.holm(q))


def test_x4_reading_rules(mod, analyze_x4):
    d = 17.99
    cases = [({"n": 40, "mean": 30.0, "t_ci": [20.0, 40.0]}, 0.001, ["benefit"]),
             ({"n": 40, "mean": -30.0, "t_ci": [-40.0, -20.0]}, 0.001, ["harm"]),
             ({"n": 40, "mean": 1.0, "t_ci": [-5.0, 7.0]}, 0.5, ["equivalent"]),
             ({"n": 40, "mean": 6.0, "t_ci": [2.0, 10.0]}, 0.01, ["benefit", "equivalent"]),
             ({"n": 40, "mean": 6.0, "t_ci": [-10.0, 25.0]}, 0.3, ["inconclusive"]),
             (None, 1.0, ["not evaluable"])]
    for sm, p, want in cases:
        assert mod.x4_reading(sm, p, d) == want
        assert analyze_x4.reading(sm, p, "lunar") == want


def x4_cells(res):
    return {c["x4"]["test"]: c for c in res["cells"] if c["group"] == "x4"}


def test_x4_label_coverage(res):
    X = res["x4"]
    for t, c in x4_cells(res).items():
        assert c["label"] == "P" and c["eval_set"] == "confirm" and c["seeds"] == {"first": 1000, "last": 1039,
                                                                                    "n_planned": 40}
        assert set(c["endpoints"]) == set(X4_EPS)
        for ep, e in c["endpoints"].items():
            assert e["label"] == "P" and e["arm_label"] == "P" and "X4_DESIGN.md" in e["label_basis"]["source"]
        assert c["instability"]["label"] == "P"
        if t in X4_TESTS:
            assert c["holm"]["family"] == "X4" and c["holm"]["holm_size"] == 3
            assert c["x4"]["reading"]
        else:
            assert t == "S1" and "holm" not in c and c["x4"]["role"] == "sensitivity"
            assert 0 < c["x4"]["p_unadjusted"] <= 1
        for ep in RETURN_UNIT + ("return_at_10pct",):
            G = res["constants"][c["task"]]["G_task"]
            assert close(c["endpoints"][ep]["pct"]["mean"], 100 * c["endpoints"][ep]["paired"]["mean"] / G)
    kinds = {k["kind"] for k in res["contrasts"] if k["kind"].startswith("x4_")}
    assert kinds <= {"x4_within_seed", "x4_welch_unpaired"}
    for k in res["contrasts"]:
        if k["kind"].startswith("x4_"):
            assert k["label"] == "D" and all(e["label"] == "D" for e in k["endpoints"].values())
            assert "X4_DESIGN.md" in k["label_basis"]["source"]
    for a in X["arms"].values():
        assert a["label"] == "P" and a["eval_set"] == "confirm" and a["planned"] == 40
    for task in ("lunar", "hopper"):
        for r in res["lr_tables"][task]["x4_rows"]:
            assert r["flag"] == "large-n X4 (seeds 1000-1039, confirm eval) [P]" and r["label_paired"] == "P"
            assert r["eval_set"] == "confirm" and r["x4"]
    for s in res["speed_vs_final"]:
        if s["cell"].startswith("x4."):
            assert s["labels"] == {"auc": "P", "return_at_50pct": "P", "final": "P", "det_final": "P",
                                   "pattern": "PH"}
    # the old large_n_rows are untouched: X4 rows live in x4_rows only
    assert not any(str(r.get("cell") or "").startswith("x4.") for t in ("lunar", "hopper")
                   for r in res["lr_tables"][t]["large_n_rows"])


def test_x4_holm_family_in_json(res, mod):
    H = res["x4"]["holm_family"]
    assert H["members"] == list(X4_TESTS) and H["holm_size"] == 3 and H["label"] == "P"
    raw = {k: (v if v is not None else float("nan")) for k, v in H["p_raw"].items()}
    assert H["p_holm"] == pytest.approx(mod.holm_fixed(raw))
    cells = x4_cells(res)
    for t in X4_TESTS:
        tt = res["x4"]["tests"][t]
        if t in cells:
            sm = cells[t]["endpoints"]["undisc_auc"]["paired"]
            assert H["p_raw"][t] == sm["sign_flip"]["p"] and cells[t]["holm"]["p_holm"] == H["p_holm"][t]
            want = mod.x4_reading(sm, H["p_holm"][t], res["constants"][cells[t]["task"]]["delta"])
            assert tt["reading"] == want == cells[t]["x4"]["reading"]
        else:   # not evaluable: enters Holm as p = 1
            assert H["p_raw"][t] is None and tt["reading"] == ["not evaluable"]
            assert H["p_holm"][t] == 1.0


def test_x4_interim_flag(res):
    X = res["x4"]
    rs = X["run_status"]
    assert rs["planned"] == 240 and rs["complete"] + rs["failed_terminal"] + rs["pending"] == 240
    assert X["interim"] == (rs["pending"] > 0)
    entries = ([c for c in res["cells"] if c["group"] == "x4"]
               + [k for k in res["contrasts"] if k["kind"].startswith("x4_")]
               + [s for s in res["speed_vs_final"] if s["cell"].startswith("x4.")]
               + [r for t in ("lunar", "hopper") for r in res["lr_tables"][t]["x4_rows"]]
               + list(X["arms"].values()))
    assert entries and all(e["interim"] is X["interim"] for e in entries)
    for c in res["cells"]:
        if c["group"] == "x4":
            for arm in ("off", "on"):
                st = c["x4_status"][arm]
                assert st["planned"] == 40 and st["complete"] + st["failed_terminal"] + st["pending"] == 40
    md = (ROOT / "results/consolidated/control_tables.md").read_text()
    assert ("INTERIM — X4 IS NOT COMPLETE" in md) == X["interim"]
    # not-evaluable X4 tests are listed, never silently dropped
    present = {c["id"] for c in res["cells"] if c["group"] == "x4"}
    listed = {x["id"] for x in X["not_evaluable"]}
    assert len(present) + len({i for i in listed if i.startswith("x4.")}) == 4


def test_x4_audit(res, mod):
    au = res["audit"]["x4"]
    assert au["expected_code_hash"] == "b3cf11b98b07e996" == au["frozen_code_hash"]
    assert au["manifest_sha256_matches"] and au["design_sha256_matches"] and au["analysis_sha256_matches"]
    assert all(au["analysis_libs_match"].values()) and au["manifest_run_ids_equal_planned"]
    assert au["n_manifest_runs"] == 240 and au["n_invalid"] == 0
    # unit check of the audit rule on synthetic run records (no file system access to runs)
    man = json.loads((ROOT / "configs/next_phase_x4/x4_manifest.json").read_text())
    r0 = man["runs"][0]
    base = f"{mod.R_X4}/{r0['run_id']}"
    good = {"path": base, "run_id": r0["run_id"], "exists": True, "status": "complete",
            "code_hash": "b3cf11b98b07e996", "config_hash": r0["config_hash"],
            "config_hash_recomputed": r0["config_hash"]}
    bad_code = dict(good, path=base + "x", run_id=r0["run_id"], code_hash="deadbeef")
    bad_cfg = dict(good, path=base + "y", config_hash_recomputed="0" * 64)
    unknown = dict(good, path=f"{mod.R_X4}/fu.np_x4.unknown.s1", run_id="fu.np_x4.unknown.s1")
    invalid = set()
    out = mod.x4_audit({g["path"]: g for g in (good, bad_code, bad_cfg, unknown)}, invalid)
    assert invalid == {bad_code["path"], bad_cfg["path"], unknown["path"]}
    assert out["code_hash_mismatch"] == [r0["run_id"]] and out["config_hash_recomputed_mismatch"] == [r0["run_id"]]
    assert out["not_in_manifest"] == ["fu.np_x4.unknown.s1"] and out["checked"] == 4


def test_x4_crosscheck(res):
    s = res["x4"]["crosscheck_summary"]
    if not s["present"]:
        pytest.skip("no X4 analysis JSON to cross-check against")
    assert s["n_mismatch"] == 0 and not res["x4_crosscheck_mismatches"]
    if not s["stale"]:
        assert s["n_skipped"] == 0 and s["n_compared"] > 100
        for c in x4_cells(res).values():
            if "holm" in c:
                assert c["holm"]["verified_against_x4_results"]


def test_x4_usable_range_mechanical(res):
    X = res["x4"]
    for task, u in X["usable_range"].items():
        st = [c["status"] for c in u["conditions"]]
        assert len(st) == 3 and set(st) <= {"met", "not met", "not evaluable"}
        assert u["all_met"] == (st == ["met"] * 3) == u["wording_allowed_descriptively"]
        # conditions 1-2: [D] contrasts with a verdict threshold introduced in the consolidation [PH];
        # condition 3: the design's own 'benefit' reading of a [P] test
        assert u["label"] == "D" and u["verdict_label"] == "PH" and "[PH]" in u["caveat"]
        assert [c["label"] for c in u["conditions"]] == ["D", "D", "P"]
        assert [c["verdict_label"] for c in u["conditions"]] == ["PH", "PH", "P"]
        for c in u["conditions"][:2]:
            if c["status"] != "not evaluable":
                used = [v for k, v in c["alternative_thresholds"].items() if k.endswith("(used)")]
                assert used == [c["status"]]
        # context (not a condition): SC-on at the high lr vs SC-on at 1e-3 (Stage 1)
        assert [k["contrast"] for k in u["context"]] == [
            {"lunar": "x4_lunar_on4e-3_minus_stage1_lunar_c1N_on1e-3",
             "hopper": "x4_hopper_on2e-3_minus_stage1_hopper_on1e-3"}[task]]
        for k in u["context"]:
            if k["evaluable"]:
                src = next(x for x in res["contrasts"] if x.get("x4_name") == k["contrast"])
                assert k["d"] == src["d"] and k["ci"] == src["ci"]
        c1, c2 = u["conditions"][:2]
        if c1["status"] != "not evaluable":
            assert (c1["status"] == "met") == (c1["ci"][1] < 0)
        if c2["status"] != "not evaluable":
            assert (c2["status"] == "met") == (c2["ci"][0] > -res["constants"][task]["delta"])
    w = [x["from"] for x in X["allowed_wording"]]
    r = {t: X["tests"][t]["reading"] for t in X4_TESTS}
    assert ("H2" in w) == ("benefit" in r["H2"]) and ("H3" in w) == ("benefit" in r["H3"])
    assert ("H2 and H3" in w) == ("benefit" in r["H2"] and "benefit" in r["H3"])
    for x in X["allowed_wording"]:     # wording that rests on a [PH] threshold says so
        if x["label"] == "D":
            assert x["verdict_label"] == "PH" and "[PH]" in x["caveat"]
        else:
            assert x["label"] == "P" and "verdict_label" not in x
    for g in X["grows_with_step_size"].values():
        assert g["label"] == "D" and g["verdict_label"] == "PH"


def test_lr_table_label_scope(res):
    for task in ("lunar", "hopper"):
        T = res["lr_tables"][task]
        assert T["labels_scope"].startswith("sweep_rows") and T["x4_rows_label"] == "P"
        assert all(r["label_paired"] == T["x4_rows_label"] for r in T["x4_rows"])


def test_require_x4_complete_flag(res, tmp_path):
    import os
    import subprocess
    import sys
    if not res["x4"]["interim"]:
        pytest.skip("X4 complete: the refusal path cannot be exercised")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    p = subprocess.run([sys.executable, str(SCRIPT), "--out", str(tmp_path / "o"), "--workers", "2",
                        "--require-x4-complete"], capture_output=True, text=True, env=env, timeout=600)
    assert p.returncode == 3, p.stderr[-2000:]
    assert "not terminal" in p.stderr and not (tmp_path / "o" / "control_cells.json").exists()
