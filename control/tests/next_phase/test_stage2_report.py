"""NP report builder (sc_rl.next_phase.stage2.report): builds from the end-to-end smoke outputs, copies every F-table
number from the analysis JSON, survives missing optional inputs, reads direction / persistence summaries
defensively, and writes non-empty figures.  The smoke fixture (a scratch configs / results pair with a frozen
preregistration, 60 completed tiny np_C runs, a drift file and an interim analysis) is read-only; tests that need it
skip when it is absent.  Synthetic tests build a small analysis JSON with the real statistics helpers."""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from sc_rl.next_phase import stats as ST
from sc_rl.next_phase.plan import RESULTS
from sc_rl.next_phase.stage2 import report as R
from sc_rl.utils import read_json, write_json

ROOT = Path(__file__).resolve().parents[2]
SMOKE = Path(os.environ.get("NP_SMOKE_ROOT", "/tmp/claude-554440/-ssd0-foke-score-centering/"
                                             "49fea3ab-130e-42f0-be53-9495fa0a14fe/scratchpad/fixer/smoke"))
SMOKE_ANALYSIS = SMOKE / "results" / "analysis" / "stage1.json"
SMOKE_DRIFT = SMOKE / "results" / "diagnostics" / "drift_cells.json"
needs_smoke = pytest.mark.skipif(not SMOKE_ANALYSIS.exists(), reason=f"smoke fixture {SMOKE} absent")
PNG = b"\x89PNG\r\n\x1a\n"


def same(a, b) -> bool:
    """Equality of JSON numbers with "nan" strings / None (NaN == NaN); lists elementwise."""
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return a is not None and b is not None and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    x, y = R.num(a), R.num(b)
    return (math.isnan(x) and math.isnan(y)) or x == y


def section(md: str, head: str) -> list[str]:
    lines = md.splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith(head))
    out = []
    for l in lines[i + 1:]:
        if l.startswith("## "):
            break
        out.append(l)
    return out


def table_row(lines: list[str], first: str) -> list[str]:
    for l in lines:
        if l.startswith("| "):
            cells = [c.strip() for c in l.strip().strip("|").split(" | ")]
            if cells[0].replace("\\|", "|") == first:
                return cells
    raise AssertionError(f"no table row for {first!r}")


def check_figures(paths):
    assert paths
    for p in paths:
        b = Path(p).read_bytes()
        assert b[:8] == PNG and len(b) > 2000, p


def check_f_tables(D: dict, an: dict, md: str) -> int:
    """Every number of the F1 / F2 / F3 rows equals the analysis JSON, in report_data and in the markdown."""
    n_checked = 0
    for fam, head in (("F1", "## F1"), ("F2", "## F2"), ("F3", "## F3")):
        A = an[fam]
        rows = {r["member"]: r for r in D[fam]["rows"]}
        assert list(rows) == list(A["members"])
        assert D[fam]["holm_size"] == A["holm_size"]
        sec = section(md, head)
        for m in A["members"]:
            t, r = A["tests"][m], rows[m]
            src = an["interactions" if fam == "F2" else "simple_effects"][m]["primary"]
            for k in ("n", "mean", "t_ci", "bootstrap_ci", "p", "p_holm", "significant", "direction"):
                assert same(r[k], t.get(k)), (fam, m, k, r[k], t.get(k))
                n_checked += 1
            assert same(r["y_mean_over_delta"], t.get("y_mean_over_delta"))
            assert same(r["mc_se"], (src.get("sign_flip") or {}).get("mc_se"))
            cells = table_row(sec, m)
            g = lambda v: R.fmt(v, R.F_DIGITS)  # noqa: E731
            want = [m, R.fmt(t["n"]), g(t["mean"]), R.fmt_ci(t["t_ci"], R.F_DIGITS),
                    R.fmt_ci(t["bootstrap_ci"], R.F_DIGITS), g(t.get("y_mean_over_delta")), g(t["p"]),
                    g((src.get("sign_flip") or {}).get("mc_se")), g(t["p_holm"]), "yes" if t["significant"] else "no",
                    r["reading"]]
            assert cells == want, (cells, want)
    return n_checked


# ----------------------------------------------------------------------------
# smoke fixture
# ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def smoke_report(tmp_path_factory):
    if not SMOKE_ANALYSIS.exists():
        pytest.skip("smoke fixture absent")
    out = tmp_path_factory.mktemp("rep_smoke")
    D = R.build_report(SMOKE_ANALYSIS, out, configs_root=SMOKE / "configs", results_root=SMOKE / "results",
                       drift=SMOKE_DRIFT, allow_interim_curves=True, log=lambda *_: None)   # the smoke analysis is interim
    return out, D


@needs_smoke
def test_smoke_report_builds(smoke_report):
    out, D = smoke_report
    assert (out / "report_tables.md").stat().st_size > 1000
    data = read_json(out / "report_data.json")
    assert data["schema"] == R.SCHEMA
    names = {Path(p).name for p in data["figures"]}
    assert {"fig1_forest.png", "fig2_interactions.png", "fig2b_practical.png", "fig3_curves_hopper.png",
            "fig4_dose_response.png"} <= names
    check_figures(data["figures"])
    # learning curves of the one cell with complete pairs: 30 pairs, 12-point schedule, both arms
    c = data["curves"]["stage1"]["hopper.tis_gae.L16.c2.N"]
    an = read_json(SMOKE_ANALYSIS)
    pr = data["curves"]["stage1_pairing"]["hopper.tis_gae.L16.c2.N"]
    assert pr["n_analysis"] == pr["n_plotted"] == an["simple_effects"]["hopper.tis_gae.L16.c2.N"]["primary"]["n"] == 30
    assert all(p["n_plotted"] == (p["n_analysis"] or 0) for p in data["curves"]["stage1_pairing"].values())
    assert data["curves"]["stage1_tags"]["hopper.tis_gae.L16.c2.N"] == "F3"
    for arm in ("off", "on"):
        assert c[arm]["seeds"] == sorted(an["simple_effects"]["hopper.tis_gae.L16.c2.N"]["d_by_seed"], key=int)
        assert c[arm]["n"] == 30 and c[arm]["n_points"] == 12
        assert c[arm]["tags"][0] == "step0" and c[arm]["tags"][1] == "calibration_end" and c[arm]["tags"][-1] == "final"
    # resources: the 60 complete np_C runs, run states of the frozen manifest
    assert data["resources"]["by_block"]["np_C"]["runs"] == 60
    assert data["resources"]["stage1_states"]["complete"] == 60
    assert sum(data["resources"]["stage1_states"].values()) == read_json(SMOKE / "configs" / "run_manifest.json")["n_runs"]
    assert data["resources"]["by_block"]["np_C"]["cpu_hours"] > 0
    sess = [read_json(f) for f in (SMOKE / "results" / "runs").glob("fu.np_C.*/resources/session_*.json")]
    assert data["resources"]["by_block"]["np_C"]["train_transitions"] == sum(x["train_transitions"] for x in sess)
    assert math.isclose(data["resources"]["by_block"]["np_C"]["cpu_hours"], sum(x["cpu_seconds"] for x in sess) / 3600)
    # gates and labels from the smoke gates.json / preregistration
    assert data["gates"]["source"] == "gates.json"
    assert len(data["gates"]["labels"]) == len(read_json(SMOKE / "configs" / "preregistration.json")["cells"])


@needs_smoke
def test_smoke_f_tables_equal_analysis(smoke_report):
    out, D = smoke_report
    an = read_json(SMOKE_ANALYSIS)
    md = (out / "report_tables.md").read_text()
    data = read_json(out / "report_data.json")
    assert check_f_tables(data, an, md) > 0
    # the one evaluable test: copied exactly
    r = next(r for r in data["F3"]["rows"] if r["member"] == "hopper.tis_gae.L16.c2.N")
    t = an["F3"]["tests"]["hopper.tis_gae.L16.c2.N"]
    assert r["mean"] == t["mean"] and r["p_holm"] == t["p_holm"] and r["t_ci"] == t["t_ci"]
    assert r["reading"] == "equivalent (CI within ±δ)"
    assert "INTERIM" in md


@needs_smoke
def test_smoke_other_tables_equal_analysis(smoke_report):
    out, D = smoke_report
    an = read_json(SMOKE_ANALYSIS)
    data = read_json(out / "report_data.json")
    for p, r in zip(an["practical"], data["practical"]):
        assert r["contrast"] == p["contrast"] and same(r.get("mean"), p["primary"].get("mean"))
    sec = {(r["cell"], r["metric"]): r for r in data["secondary"]["metrics"]}
    for cid, s in an["simple_effects"].items():
        for k in R.SECONDARY:
            assert same(sec[(cid, k)]["mean"], s["secondary"][k].get("mean"))
            assert same(sec[(cid, k)]["t_ci"], s["secondary"][k].get("t_ci"))
    for w in data["failures"]["worst_rank"]:
        src = an["simple_effects"][w["cell"]]["sensitivity_worst_rank"]
        assert same(w["p"], src["sign_flip"]["p"]) and same(w["mean_rank_diff"], src["mean_rank_diff"])
    dz = {c["cell"]: c for c in data["dose_response"]["cells"]}
    for cid, v in an["dose_response"]["cells"].items():
        assert same(dz[cid]["x"], v["x"]) and same(dz[cid]["y"], v["y"])
    assert data["dose_response"]["drift_input_matches_analysis"] is True
    assert same(data["dose_response"]["spearman_x_y"]["rho"], an["dose_response"]["spearman_x_y"]["rho"])


@needs_smoke
def test_smoke_missing_optional_inputs(tmp_path):
    """Only the analysis JSON: every optional section is skipped with a note, the table figures still build."""
    D = R.build_report(SMOKE_ANALYSIS, tmp_path, log=lambda *_: None)
    md = (tmp_path / "report_tables.md").read_text()
    for k in ("gates", "preregistration", "run_manifest", "drift", "direction", "persistence"):
        assert any(n.startswith(f"{k}:") for n in D["notes"]), k
    assert "_Skipped: no gates.json" in md and "_Skipped: no --drift input._" in md
    assert "_Skipped: no --direction input._" in md and "_Skipped: no --persistence input._" in md
    assert "_Skipped: no run directories" in md
    assert not any("fig3_" in Path(f).name for f in D["figures"])
    check_figures(D["figures"])
    check_f_tables(read_json(tmp_path / "report_data.json"), read_json(SMOKE_ANALYSIS), md)
    # a configs root without gates.json (only a preregistration): gates fall back to the frozen copy
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "preregistration.json").write_bytes((SMOKE / "configs" / "preregistration.json").read_bytes())
    D2 = R.build_report(SMOKE_ANALYSIS, tmp_path / "o2", configs_root=cfg, log=lambda *_: None)
    assert D2["gates"]["source"].startswith("preregistration.json") and D2["gates"]["W"]


@needs_smoke
def test_smoke_direction_and_persistence(tmp_path, smoke_report):
    an = read_json(SMOKE_ANALYSIS)
    cells = list(an["simple_effects"])[:3]
    direction = {"schema": "whatever", "cells": {c: {"cos_Ec_gJ": 0.1 * i, "cos_Ec_gJ_lo": 0.1 * i - 0.05,
                                                     "cos_Ec_gJ_hi": 0.1 * i + 0.05, "gain_diff_norm": -0.02 * i,
                                                     "gain_diff_norm_se": 0.01, "n_batches": 64, "label": "x"}
                                                 for i, c in enumerate(cells)}}
    persistence = {cells[0]: {"r050": {"corr": {"mean": 0.8, "ci": [0.7, 0.9]}}, "half_life_rounds": 3.5},
                   cells[1]: {"r050": {"corr": {"mean": "nan", "ci": ["nan", "nan"]}}}, "computed_utc": "t"}
    dp, pp = tmp_path / "dir.json", tmp_path / "per.json"
    write_json(dp, direction)
    write_json(pp, persistence)
    D = R.build_report(SMOKE_ANALYSIS, tmp_path / "out", configs_root=SMOKE / "configs", drift=SMOKE_DRIFT,
                       direction=dp, persistence=pp, curves=False, log=lambda *_: None)
    names = {Path(f).name for f in D["figures"]}
    assert {"fig5_direction.png", "fig6_persistence.png"} <= names
    check_figures(D["figures"])
    assert D["direction"]["metrics"][:2] == ["cos_Ec_gJ", "gain_diff_norm"]
    m = D["direction"]["cells"][cells[1]]
    assert {k: m["cos_Ec_gJ"][k] for k in ("value", "lo", "hi")} == {"value": 0.1, "lo": 0.1 - 0.05, "hi": 0.1 + 0.05}
    assert m["gain_diff_norm"]["se"] == 0.01
    assert D["direction"]["plotted_metrics"] == ["cos_Ec_gJ", "gain_diff_norm"]          # n_batches is a count
    p = D["persistence"]["cells"]
    assert p[cells[0]]["r050/corr"] == {"value": 0.8, "lo": 0.7, "hi": 0.9, "interval": "ci"}
    assert p[cells[0]]["half_life_rounds"] == {"value": 3.5}
    md = (tmp_path / "out" / "report_tables.md").read_text()
    assert f"| {cells[1]} | cos_Ec_gJ | 0.1 | [0.05, 0.15] (lo/hi) |  |  |" in md
    assert f"| {cells[1]} | gain_diff_norm | -0.02 |  | 0.01 |  |" in md


def test_cell_metrics_defensive_layouts():
    assert R.cell_metrics(None) == {} and R.cell_metrics([1, 2]) == {} and R.cell_metrics({"foo": 1}) == {}
    assert R.cell_metrics({"per_cell": {"a.b": {"x_ci": [1, 2], "x": 1.5, "flag": True, "s": "text"}}}) == \
        {"a.b": {"x": {"lo": 1.0, "hi": 2.0, "value": 1.5, "interval": "x_ci"}}}
    got = R.cell_metrics({"lunar.x": {"g": {"estimate": 2, "lower": 1, "upper": 3, "n": 10}}, "_meta": {"a.b": 1}})
    assert got == {"lunar.x": {"g": {"value": 2.0, "lo": 1.0, "hi": 3.0, "interval": "lower/upper", "n": 10.0}}}
    # sc_rl.next_phase.stage2.direction.summarize layout: {"cells": {"<cell>|<arm>": {..., "stats": {name: {...}}}}}
    d = {"format": "np_stage2_direction_v1_summary",
         "cells": {"lunar.tis_gae.L16.c1.N|off": {"cell": "lunar.tis_gae.L16.c1.N", "arm": "off", "blocks": ["np_A"],
                                                  "seeds": [300, 301], "names": ["diag_050"], "n_checkpoints": 4,
                                                  "stats": {"cos.c.gJ": {"n": 4, "n_seeds": 2, "mean": 0.12,
                                                                         "median": 0.1, "seed_means": {"300": 0.1},
                                                                         "n_pos": 3, "seed_boot_ci95": [0.01, 0.2]},
                                                            "gainn.diff.gJ": {"n": 4, "mean": -0.001,
                                                                              "seed_boot_ci95": None}}}}}
    got = R.cell_metrics(d)["lunar.tis_gae.L16.c1.N|off"]
    assert got["cos.c.gJ"] == {"value": 0.12, "lo": 0.01, "hi": 0.2, "interval": "seed_boot_ci95", "n": 4.0}
    assert got["gainn.diff.gJ"] == {"value": -0.001, "n": 4.0} and got["n_checkpoints"] == {"value": 4.0}
    assert R._metric_order({"c": got}, R.PREFER_DIRECTION)[:2] == ["cos.c.gJ", "gainn.diff.gJ"]
    # sc_rl.next_phase.stage2.persistence.summarize layout: pairs / groups with rho_pooled, af_pooled, bootstrap q05/q95
    pz = {"pairs": [{"x": 1}], "cells": {"lunar.tis_gae.L16.c1.N": {
        "pairs": {"seq": {"all": {"n_pairs": 9, "gap_rounds_mean": 3.0, "seeds": [0],
                                  "corr": {"rho_pooled": 0.4, "n_items": 9, "per_seed": {"0": 0.4},
                                           "bootstrap": {"q05": 0.1, "q50": 0.4, "q95": 0.6}}}}},
        "groups": {"g05": {"k_by_seed": {"0": 4}, "af_corr": {"af_pooled": 2.5, "per_seed": {"0": 2.5},
                                                               "bootstrap": {"n_seeds": 1}},
                           "r_accum": {"pooled": 0.3, "definition": "text"}}}}}}
    got = R.cell_metrics(pz)["lunar.tis_gae.L16.c1.N"]
    assert got["pairs/seq/all/corr"] == {"value": 0.4, "lo": 0.1, "hi": 0.6, "interval": "bootstrap q05-q95", "n": 9.0}
    assert got["groups/g05/af_corr"] == {"value": 2.5} and got["groups/g05/r_accum"] == {"value": 0.3}
    assert not any("per_seed" in k or "k_by_seed" in k for k in got)
    assert R._metric_order({"c": got}, R.PREFER_PERSISTENCE)[:3] == ["pairs/seq/all/corr", "groups/g05/af_corr",
                                                                    "groups/g05/r_accum"]


# ----------------------------------------------------------------------------
# synthetic analysis: every reading, exact copying
# ----------------------------------------------------------------------------

DELTA = {"lunar": 17.988964478165354, "hopper": 56.50957265626965}
EQ = {"lunar": {"equiv": DELTA["lunar"]}, "hopper": {"equiv": DELTA["hopper"], "large": 2 * DELTA["hopper"]}}
SYN = {  # cell: (task, family or None, mean, sd, n, expected reading)
    "lunar.tis_gae.L16.c1.N": ("lunar", "F1", 30.0, 10.0, 80, "benefit"),
    "hopper.tis_gae.L4.c1.N": ("hopper", "F1", 0.0, 50.0, 200, "equivalent (CI within ±δ)"),
    "lunar.tis_gae.L16.c2.N": ("lunar", "F3", -25.0, 10.0, 80, "harm"),
    "lunar.tis_gae.L16.c2.W": ("lunar", "F3", 5.0, 100.0, 80, "inconclusive"),
    "hopper.tis_gae.L4.c2.N": ("hopper", "F3", 30.0, 200.0, 100, "large effect excluded (CI within ±2δ)"),
    "lunar.tis_gae.L16.c1.W": ("lunar", "F3", 40.0, 10.0, 80, "benefit"),
    "hopper.tis_gae.L4.c1.Z": ("hopper", None, 100.0, 50.0, 100, None),
}
FLIPS = 2000


def _holm_family(members, res, alpha=0.05):
    """The analysis' Holm-over-the-frozen-family rule (sc_rl.next_phase.analyze.analyze.holm_family)."""
    ps = {m: R.num(res[m]["primary"]["sign_flip"]["p"]) if "sign_flip" in res[m]["primary"] else float("nan")
          for m in members}
    adj = ST.holm({m: p if math.isfinite(p) else 1.0 for m, p in ps.items()})
    out = {"members": members, "holm_size": len(members), "tests": {}}
    for m in members:
        p = res[m]["primary"]
        r = {"p": ps[m], "p_holm": adj[m] if math.isfinite(ps[m]) else float("nan"), "mean": p.get("mean", float("nan")),
             "t_ci": p.get("t_ci"), "bootstrap_ci": p.get("bootstrap_ci"), "n": p["n"]}
        r["significant"] = bool(math.isfinite(r["p_holm"]) and r["p_holm"] < alpha)
        r["direction"] = ("positive" if r["mean"] > 0 else "negative" if r["mean"] < 0 else "zero") \
            if math.isfinite(r["mean"]) else None
        for k in ("ci_inside_pm_equiv", "ci_inside_pm_large", "equiv_margin", "large_margin", "y_mean_over_delta"):
            if k in p:
                r[k] = p[k]
        out["tests"][m] = r
    return out


def synth_analysis() -> dict:
    rng = np.random.default_rng(7)
    simple, d_of = {}, {}
    for cid, (task, fam, mu, sd, n, _) in SYN.items():
        d = mu + sd * rng.standard_normal(n)
        d = d - d.mean() + mu                                                   # exact mean, deterministic reading
        d_of[cid] = {300 + i: float(x) for i, x in enumerate(d)}
        test = fam is not None
        prim = ST.summarize(d_of[cid], delta=DELTA[task], equiv=EQ[task].get("equiv"), large=EQ[task].get("large"),
                            flips=FLIPS if test else 0, n_boot=500)
        sec = {k: ST.summarize(d[:10] * 0.1, flips=0, n_boot=200) for k in R.SECONDARY}
        sec["unstable_rate"] = {"on": {"n": n, "rate": 0.1}, "off": {"n": n, "rate": 0.2}}
        sec["unstable_paired_diff"] = ST.summarize(np.r_[np.zeros(n - 4), -np.ones(4)], flips=0, n_boot=200)
        cnt = {"planned": n, "complete_valid": n, "failed": 0, "unfinished": 0, "audit_invalid": 0}
        simple[cid] = {"label": "confirmatory" if test else "exploratory", "family": fam, "task": task,
                       "reasons": [] if test else ["G1: Z at c1 fail (weak threshold)"], "n_planned_seeds": n,
                       "counts": {"on": dict(cnt), "off": dict(cnt)}, "pairs_missing_or_failed": [], "primary": prim,
                       "test": test, "secondary": sec, "d_by_seed": {str(k): v for k, v in d_of[cid].items()}}
        if test:
            simple[cid]["sensitivity_worst_rank"] = ST.worst_rank_test(d_of[cid], {s: 0.0 for s in d_of[cid]}, FLIPS)
    F1 = _holm_family([c for c, v in SYN.items() if v[1] == "F1"], simple)
    F3 = _holm_family([c for c, v in SYN.items() if v[1] == "F3"], simple)
    inter = {}
    for a, b, conf in (("lunar.tis_gae.L16.c1.W", "lunar.tis_gae.L16.c1.N", True),
                       ("hopper.tis_gae.L4.c1.N", "hopper.tis_gae.L4.c2.N", True),
                       ("hopper.tis_gae.L4.c1.Z", "hopper.tis_gae.L4.c1.N", False)):
        task = SYN[a][0]
        it = ST.interaction(d_of[a], d_of[b])
        inter[f"d({a}) - d({b})"] = {"task": task, "a": a, "b": b, "confirmatory": conf, "n_shared_seeds": 80,
                                     "missing": it["missing_or_failed"],
                                     "primary": ST.summarize(it["d"], delta=DELTA[task], equiv=EQ[task].get("equiv"),
                                                             large=EQ[task].get("large"), flips=FLIPS if conf else 0,
                                                             n_boot=500),
                                     **({} if conf else {"excluded_because": f"{a} is exploratory"})}
    F2 = _holm_family([k for k, v in inter.items() if v["confirmatory"]], inter)
    prac = [{"task": "hopper", "a": {"cell": "hopper.tis_gae.L4.c1.Z", "arm": "on", "label": "exploratory"},
             "b": {"cell": "hopper.tis_gae.L4.c1.N", "arm": "off", "label": "confirmatory"},
             "contrast": "hopper.tis_gae.L4.c1.Z[on] - hopper.tis_gae.L4.c1.N[off]",
             "primary": ST.summarize([1.0, 2.0, 3.0, 4.0], delta=DELTA["hopper"], equiv=EQ["hopper"]["equiv"],
                                     large=EQ["hopper"]["large"], flips=0, n_boot=200), "missing_or_failed": [301]}]
    dose_cells = {c: {"x": 0.1 * i - 0.2, "y": s["primary"]["y_mean_over_delta"], "label": s["label"], "S_off": 0.01 * i,
                      "noise_var_ratio_sc_over_base": {"off": 0.9, "on": 0.95}, "n_checkpoints_off": 20}
                  for i, (c, s) in enumerate(simple.items())}
    return {"schema": "np_stage1_analysis_v1", "computed_utc": "2026-11-07T00:00:00Z", "as_preregistered": True,
            "deviations": [], "interim": False, "runs": {"frozen": 10, "terminal": 10},
            "audit": {"checked": 10, "code_hash_mismatch": [], "config_hash_mismatch": [], "frozen_code_hash": "x"},
            "rules": {"alpha": 0.05, "ci_level": 0.95, "flips": FLIPS, "signflip_seed": 12345,
                      "bootstrap_resamples": 500, "significant": "Holm-adjusted MC sign-flip p < alpha",
                      "equivalence": "paired-t CI inside +-margin", "endpoints": {"equivalence": EQ}},
            "F1": F1, "F2": F2, "F3": F3, "interactions": inter, "simple_effects": simple, "practical": prac,
            "dose_response": {"status": "ok", "cells": dose_cells,
                              "spearman_x_y": {"n": 7, "rho": 0.25, "p": 0.6},
                              "spearman_x_abs_y": {"n": 7, "rho": -0.1, "p": 0.8}, "drift_file": "x",
                              "drift_computed_utc": "t"}}


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    an = synth_analysis()
    write_json(d / "stage1.json", an)                       # through write_json: NaN -> "nan", as the real file
    D = R.build_report(d / "stage1.json", d / "out", log=lambda *_: None)
    return d, read_json(d / "stage1.json"), D


def test_synthetic_readings_and_numbers(synth):
    d, an, D = synth
    md = (d / "out" / "report_tables.md").read_text()
    data = read_json(d / "out" / "report_data.json")
    assert check_f_tables(data, an, md) >= 8 * 7
    got = {r["member"]: r["reading"] for f in ("F1", "F3") for r in data[f]["rows"]}
    want = {c: v[5] for c, v in SYN.items() if v[1]}
    assert got == want
    f2 = {r["member"]: r["reading"] for r in data["F2"]["rows"]}
    # d = 40 - 30 = 10 with a CI of about +-3: significant and inside +-delta (18), both listed
    assert f2["d(lunar.tis_gae.L16.c1.W) - d(lunar.tis_gae.L16.c1.N)"] == \
        "positive (d(a) > d(b)); equivalent (CI within ±δ)"
    # exploratory cell and excluded interaction: CI only, labelled, never benefit / harm
    ex = {r["cell"]: r for r in data["exploratory"]["cells"]}
    assert set(ex) == {"hopper.tis_gae.L4.c1.Z"} and ex["hopper.tis_gae.L4.c1.Z"]["ci_flags"].startswith("CI > 0")
    assert same(ex["hopper.tis_gae.L4.c1.Z"]["mean"], an["simple_effects"]["hopper.tis_gae.L4.c1.Z"]["primary"]["mean"])
    xi = data["exploratory"]["interactions"]
    assert len(xi) == 1 and xi[0]["excluded_because"] == "hopper.tis_gae.L4.c1.Z is exploratory"
    assert "EXPLORATORY" in section(md, "## Exploratory cells")[0] or "EXPLORATORY" in md
    expl = "\n".join(section(md, "## Exploratory cells"))
    assert "benefit" not in expl and "harm" not in expl
    # practical contrast (CI only) and the dose-response Spearman copied
    pr = data["practical"][0]
    assert same(pr["t_ci"], an["practical"][0]["primary"]["t_ci"]) and pr["n_missing_or_failed"] == 1
    assert data["dose_response"]["spearman_x_y"] == {"n": 7, "rho": 0.25, "p": 0.6}
    assert "rho = 0.25, p = 0.6, n = 7" in md
    names = {Path(f).name for f in data["figures"]}
    assert {"fig1_forest.png", "fig2_interactions.png", "fig2b_practical.png", "fig4_dose_response.png"} <= names
    check_figures(data["figures"])


def test_reading_rules():
    base = {"n": 10, "mean": 1.0, "delta": 10.0, "large_margin": 20.0}
    assert R.confirmatory_reading({"n": 0}) == "no complete pairs"
    assert R.confirmatory_reading({**base, "significant": True, "direction": "negative"}) == "harm"
    assert R.confirmatory_reading({**base, "significant": True, "direction": "positive", "ci_inside_pm_equiv": True}) \
        == "benefit; equivalent (CI within ±δ)"
    assert R.confirmatory_reading({**base, "ci_inside_pm_equiv": True, "ci_inside_pm_large": True}) == "equivalent (CI within ±δ)"
    assert R.confirmatory_reading({**base, "ci_inside_pm_large": True}) == "large effect excluded (CI within ±2δ)"
    assert R.confirmatory_reading({**base, "significant": False}) == "inconclusive"
    assert R.confirmatory_reading({**base, "significant": True, "direction": "negative"}, interaction=True) \
        == "negative (d(a) < d(b))"
    assert R.ci_flags({"n": 1, "mean": 1.0, "t_ci": ["nan", "nan"]}) == "n < 2: no CI"
    assert R.ci_flags({"n": 5, "mean": -2.0, "t_ci": [-3, -1], "ci_excludes_zero": True}) == "CI < 0"


def test_dose_joined_from_drift_when_analysis_pending(tmp_path):
    an = synth_analysis()
    an["dose_response"] = {"status": "pending: run `run_next.py drift` (manifest mode) first", "cells": {}}
    drift = {"computed_utc": "t", "mode": "manifest", "names": ["diag_050", "diag_090"], "seeds_per_cell": 10,
             "cells": {c: {"label": "confirmatory", "off": {"S": 0.04, "x_signed_sqrt_S": 0.2, "n_checkpoints": 20,
                                                             "noise_var_ratio_sc_over_base": 0.9},
                           "on": {"S": 0.01, "x_signed_sqrt_S": 0.1, "n_checkpoints": 20,
                                  "noise_var_ratio_sc_over_base": 0.95}} for c in list(an["simple_effects"])[:3]}}
    write_json(tmp_path / "a.json", an)
    write_json(tmp_path / "d.json", drift)
    D = R.build_report(tmp_path / "a.json", tmp_path / "o", drift=tmp_path / "d.json", log=lambda *_: None)
    dz = D["dose_response"]
    assert dz["source"].startswith("joined") and dz["spearman_x_y"] is None
    pts = [c for c in dz["cells"] if R.finite(c["x"])]
    assert len(pts) == 3 and all(c["x"] == 0.2 for c in pts)
    assert any(Path(f).name == "fig4_dose_response.png" for f in D["figures"])
    assert len(D["drift"]["rows"]) == 6
    md = (tmp_path / "o" / "report_tables.md").read_text()
    assert "Spearman (x, y): not in the analysis JSON" in md


# ----------------------------------------------------------------------------
# learning curves, CLI guard, real pilot runs (read-only)
# ----------------------------------------------------------------------------


def _fake_run(d: Path, ys, steps, state="complete", tags=None):
    d.mkdir(parents=True)
    tags = tags or (["step0", "calibration_end"] + ["interval"] * (len(ys) - 3) + ["final"])
    with open(d / "eval.jsonl", "w") as f:
        for i, (t, x, y) in enumerate(zip(tags, steps, ys)):
            f.write(json.dumps({"tag": t, "eval_index": i, "env_steps": x,
                                "learner": {"undisc_return": y, "disc_return": y / 2}}) + "\n")
    (d / "status.json").write_text(json.dumps({"state": state}))
    (d / "manifest.json").write_text(json.dumps({"config": {"sc": False}}))


def test_mean_se_curve_and_pilot_groups(tmp_path):
    runs = tmp_path / "runs"
    steps = [0, 20, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    _fake_run(runs / "fu.pilot_stress.lunar.tis_gae.L16.c1.5.N.s0", list(range(12)), steps)
    _fake_run(runs / "fu.pilot_stress.lunar.tis_gae.L16.c1.5.N.s1", [y + 2 for y in range(12)], [s + 2 for s in steps])
    _fake_run(runs / "fu.pilot_stress.lunar.tis_gae.L16.c1.5.N.s2", list(range(11)), steps[:11],
              tags=["step0", "calibration_end"] + ["interval"] * 8 + ["final"])        # other schedule: excluded
    _fake_run(runs / "fu.pilot_stress.lunar.tis_gae.L16.c1.5.N.s3", list(range(12)), steps, state="error")
    g = R.pilot_curve_groups(tmp_path)
    assert list(g) == ["lunar.tis_gae.L16.c1.5.N"] and len(g["lunar.tis_gae.L16.c1.5.N"]["off"]) == 3
    c = R.curves_data(g)["lunar.tis_gae.L16.c1.5.N"]["off"]
    assert c["n"] == 2 and c["excluded_schedule"] == ["fu.pilot_stress.lunar.tis_gae.L16.c1.5.N.s2"]
    assert c["mean"] == [y + 1.0 for y in range(12)] and c["x_mean"] == [s + 1.0 for s in steps]
    assert np.allclose(c["se"], np.std([0, 2], ddof=1) / math.sqrt(2))
    assert R.short_cell("lunar.tis_gae.L16.c1.5.N") == "tis_gae L16 c1.5 N"
    out = R.build_pilot_curves(tmp_path, tmp_path / "rep", log=lambda *_: None)
    check_figures(out["figures"])


def _cli():
    spec = importlib.util.spec_from_file_location("np_report_cli", ROOT / "scripts" / "next_phase" / "report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_guards_and_runs(tmp_path, synth):
    cli = _cli()
    d, an, _ = synth
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    assert cli.main(["--analysis", str(d / "stage1.json"), "--configs-root", str(cfg), "--results-root",
                     str(tmp_path / "res"), "--out", str(cfg / "report")]) == 2
    assert cli.main(["--analysis", str(d / "stage1.json"), "--configs-root", str(cfg), "--results-root",
                     str(tmp_path / "res"), "--out", str(tmp_path / "res" / "runs" / "x")]) == 2
    assert not (cfg / "report").exists()
    assert cli.main(["--analysis", str(d / "stage1.json"), "--configs-root", str(cfg), "--results-root",
                     str(tmp_path / "res"), "--out", str(tmp_path / "ok")]) == 0
    assert (tmp_path / "ok" / "report_tables.md").exists() and (tmp_path / "ok" / "report_data.json").exists()
    with pytest.raises(SystemExit):
        cli.main(["--out", str(tmp_path / "no_analysis")])


PILOTS = sorted((RESULTS / "runs").glob("fu.pilot_stress.*")) if (RESULTS / "runs").is_dir() else []


@pytest.mark.skipif(len(PILOTS) < 45, reason="real Stage 0 pilot runs absent")
def test_real_pilot_curves_read_only(tmp_path):
    """The 45 real SC-off pilots: 15 configs x 3 complete seeds on the 12-point schedule (read-only)."""
    g = R.pilot_curve_groups(RESULTS)
    assert len(g) == 15 and all(set(v) == {"off"} and len(v["off"]) == 3 for v in g.values())
    cd = R.curves_data(g)
    assert all(v["off"]["n"] == 3 and v["off"]["n_points"] == 12 for v in cd.values())
    p = R.fig_curves({k: v for k, v in cd.items() if k.startswith("lunar.")}, tmp_path / "lunar.png", "lunar pilots")
    check_figures([p])


# ----------------------------------------------------------------------------
# review fixes: unreadable inputs, finite-only intervals, margins / precision, curve pairing, interim gating
# ----------------------------------------------------------------------------


def test_unreadable_optional_inputs_are_skipped(tmp_path, synth):
    d, an, _ = synth
    bad = {"direction": "{not json", "persistence": "", "drift": "[1, 2]"}
    paths = {}
    for k, txt in bad.items():
        paths[k] = tmp_path / f"{k}.json"
        paths[k].write_text(txt)
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "gates.json").write_text("{trunc")
    (cfg / "preregistration.json").write_text("null")
    D = R.build_report(d / "stage1.json", tmp_path / "o", configs_root=cfg, drift=paths["drift"],
                       direction=paths["direction"], persistence=tmp_path, log=lambda *_: None)   # a directory too
    notes = {n.split(":")[0]: n for n in D["notes"]}
    for k in ("gates", "preregistration", "drift", "direction", "persistence"):
        assert "unreadable" in notes[k] and "treated as absent" in notes[k], (k, notes.get(k))
        assert D["inputs"][k]["error"] and not D["inputs"][k]["present"]
    assert "not a JSON object (list)" in notes["drift"] and "JSONDecodeError" in notes["direction"]
    assert "IsADirectoryError" in notes["persistence"]
    md = (tmp_path / "o" / "report_tables.md").read_text()
    assert f"_Skipped: --direction input {paths['direction']} unreadable" in md
    assert f"_Skipped: --drift input {paths['drift']} unreadable" in md
    assert "gates.json unreadable" in md
    check_f_tables(read_json(tmp_path / "o" / "report_data.json"), an, md)
    # the required analysis JSON still raises
    (tmp_path / "bad_an.json").write_text("{")
    with pytest.raises(ValueError):
        R.build_report(tmp_path / "bad_an.json", tmp_path / "o2", log=lambda *_: None)


def test_finite_only_bootstrap_is_a_conditional_interval(tmp_path):
    boot_nan = {"n_seeds": 3, "resamples": 27, "n_nan": 4, "finite_only": {"q05": -0.16, "q50": -0.13, "q95": 0.37}}
    pz = {"cells": {"lunar.tis_gae.L16.c1.N": {"pairs": {"cross": {"all": {
        "corr": {"rho_pooled": -0.13, "n_items": 48, "bootstrap": boot_nan},
        "base": {"rho_pooled": None, "num": 0.1, "den_a": 1.0, "n_items": 3, "bootstrap": dict(boot_nan, n_nan=23)},
        "corr_base": {"rho_pooled": 0.2, "n_items": 48, "bootstrap": {"q05": 0.1, "q95": 0.3, "n_nan": 0}}}}}}}}
    got = R.cell_metrics(pz)["lunar.tis_gae.L16.c1.N"]
    c = got["pairs/cross/all/corr"]
    assert (c["value"], c["lo"], c["hi"], c["conditional"], c["n_nan"]) == (-0.13, -0.16, 0.37, True, 4.0)
    assert "finite resamples only (n_nan=4 of 27)" in c["interval"]
    b = got["pairs/cross/all/base"]                      # undefined pooled value: NaN, not flattened into sub-keys
    assert math.isnan(b["value"]) and b["conditional"] and b["n_nan"] == 23.0
    assert not any(k.startswith("pairs/cross/all/base/") for k in got)
    assert got["pairs/cross/all/corr_base"] == {"value": 0.2, "lo": 0.1, "hi": 0.3, "interval": "bootstrap q05-q95",
                                                "n": 48.0}
    md = "\n".join(R._metric_md(R.cell_metrics(pz), ["pairs/cross/all/corr"]))
    assert "| -0.13 | [-0.16, 0.37] (bootstrap q05-q95 of the finite resamples only (n_nan=4 of 27): conditional) |" in md
    p, shown = R.fig_metric_bars(R.cell_metrics(pz), tmp_path / "f.png", "t")
    check_figures([p])


def test_margins_printed_and_confirmatory_precision(tmp_path):
    an = synth_analysis()
    m = an["F1"]["members"][0]
    an["F1"]["tests"][m].update(p=0.02499755, p_holm=0.0499951, significant=True)   # 4 digits would print 0.05
    write_json(tmp_path / "a.json", an)
    D = R.build_report(tmp_path / "a.json", tmp_path / "o", log=lambda *_: None)
    md = (tmp_path / "o" / "report_tables.md").read_text()
    row = table_row(section(md, "## F1"), m)
    assert row[8] == "0.0499951" and row[9] == "yes" and row[10].startswith("benefit")
    assert D["margins"]["hopper"] == {"delta": DELTA["hopper"], "delta_source": "analysis", "equiv": DELTA["hopper"],
                                      "large": 2 * DELTA["hopper"]}
    f1 = "\n".join(section(md, "## F1"))
    assert "- lunar: δ = 17.989 (analysis); equivalence margin ±17.989; large-effect margin none" in f1
    assert "- hopper: δ = 56.5096 (analysis); equivalence margin ±56.5096; large-effect margin ±113.019" in f1
    assert "large-effect margin ±113.019" in "\n".join(section(md, "## F2"))
    assert "Hopper ±2δ" not in md


def test_stage1_curves_follow_the_analysis_pairs(tmp_path):
    """Curve seeds = the analysis' d_by_seed: a pair completed after the analysis is not drawn, a pair with another
    eval schedule is dropped from both arms, and a cell the analysis lacks falls back to the live rule (noted)."""
    an = synth_analysis()
    cell, other = "lunar.tis_gae.L16.c1.N", "hopper.tis_gae.L99.c1.N"
    an["simple_effects"][cell]["d_by_seed"] = {"0": 1.0, "1": 2.0, "2": "nan", "3": -1.0, "5": 0.5}
    an["interim"] = True
    an["runs"] = {"frozen": 20, "terminal": 19}
    res, cfg = tmp_path / "res", tmp_path / "cfg"
    cfg.mkdir()
    steps = [0, 20, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    rows = []
    for c in (cell, other):
        for s in range(5):
            for arm in ("off", "on"):
                rid = f"fu.np_A.{c}.{arm}.s{s}"
                rows.append({"run_id": rid, "np": {"cell": c, "arm": arm}, "spec": {"seed": s}, "config_hash": "x"})
                odd = c == cell and s == 3 and arm == "on"
                _fake_run(res / "runs" / rid, [float(s) + (arm == "on")] * (11 if odd else 12),
                          steps[:11] if odd else steps,
                          state="running" if (c == other and s == 4 and arm == "off") else "complete",
                          tags=(["step0", "calibration_end"] + ["interval"] * 8 + ["final"]) if odd else None)
    man = {"runs": rows, "n_runs": len(rows)}
    write_json(cfg / "run_manifest.json", man)
    g = R.stage1_curve_groups(res, man, None, an)
    assert sorted(g[cell]["pairs"]) == ["0", "1", "3"] and g[cell]["n_analysis"] == 4      # 2: NaN d; 4: not in it
    assert g[cell]["dropped"] == [{"seed": "5", "why": "off: not in the manifest, on: not in the manifest"}]
    assert sorted(g[other]["pairs"]) == ["0", "1", "2", "3"] and "audit SKIPPED" in g[other]["source"]
    cd, pairing = R.stage1_curves_data(g)
    assert cd[cell]["off"]["seeds"] == cd[cell]["on"]["seeds"] == ["0", "1"]
    assert cd[cell]["off"]["n"] == cd[cell]["on"]["n"] == pairing[cell]["n_plotted"] == 2
    assert pairing[cell]["excluded"] == [{"seed": "3", "arms": ["on"],
                                          "reason": "eval schedule differs from the modal one (on)"}]
    assert cd[cell]["on"]["mean"] == [1.5] * 12 and cd[cell]["off"]["mean"] == [0.5] * 12
    write_json(tmp_path / "a.json", an)
    # interim analysis: no Stage 1 curves by default (a note says why), drawn with allow_interim_curves
    D = R.build_report(tmp_path / "a.json", tmp_path / "o", configs_root=cfg, results_root=res, log=lambda *_: None)
    assert "stage1" not in D["curves"] and not any("fig3_curves" in f for f in D["figures"])
    assert any("analysis is interim" in n for n in D["notes"])
    assert "_Skipped: learning curves: not drawn because the analysis is interim" in \
        (tmp_path / "o" / "report_tables.md").read_text()
    D = R.build_report(tmp_path / "a.json", tmp_path / "o2", configs_root=cfg, results_root=res,
                       allow_interim_curves=True, log=lambda *_: None)
    assert {"fig3_curves_lunar.png", "fig3_curves_hopper.png"} <= {Path(f).name for f in D["figures"]}
    assert D["curves"]["stage1_tags"] == {cell: "F1", other: "not in the analysis"}
    assert any("fewer pairs plotted than the analysis has" in n and f"{cell}: 2 of 4" in n for n in D["notes"])
    assert any("live run states" in n and other in n for n in D["notes"])
    md = (tmp_path / "o2" / "report_tables.md").read_text()
    row = table_row(section(md, "## Learning curves"), cell)
    assert row[1:4] == ["F1", "4", "2"] and "3 (eval schedule differs" in row[4] and "5 (off: not in the manifest" in row[4]
    check_figures(D["figures"])
    # the CLI flag
    cli = _cli()
    assert cli.main(["--analysis", str(tmp_path / "a.json"), "--configs-root", str(cfg), "--results-root", str(res),
                     "--out", str(tmp_path / "o3"), "--allow-interim-curves"]) == 0
    assert (tmp_path / "o3" / "figures" / "fig3_curves_lunar.png").exists()


def test_interim_banner_and_cell_tags():
    an = synth_analysis()
    assert R.interim_text(an) is None
    an.update(interim=True, runs={"frozen": 10, "terminal": 7})
    t = R.interim_text(an)
    assert t.startswith("INTERIM analysis") and "7/10 frozen runs terminal" in t
    assert R.cell_tag(an, "lunar.tis_gae.L16.c1.N") == "F1" and R.cell_tag(an, "hopper.tis_gae.L4.c1.Z") == "exploratory"
    assert R.cell_tag(an, "nope.x") == "not in the analysis"
