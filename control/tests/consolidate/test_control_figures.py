"""Fast checks of scripts/consolidate/control_figures.py: the evidence-to-marker mapping, that every plotted number
comes from results/consolidated/control_cells.json, and the learning-curve aggregation (one small cell only)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CELLS = ROOT / "results" / "consolidated" / "control_cells.json"
SCRIPT = ROOT / "scripts" / "consolidate" / "control_figures.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("control_figures", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def res():
    if not CELLS.exists():
        pytest.skip("run scripts/consolidate/control_evidence.py first")
    return json.loads(CELLS.read_text())


def test_fill_kind(mod):
    assert mod.fill_kind("C", "confirm") == "filled"
    assert mod.fill_kind("P", "confirm") == "filled"
    assert mod.fill_kind("D", "confirm") == "filled"
    assert mod.fill_kind("E", "confirm") == "half"
    assert mod.fill_kind("PH", "confirm") == "half"
    assert mod.fill_kind("E", "tuning") == "open"
    assert mod.fill_kind("PH", "tuning") == "open"
    with pytest.raises(ValueError):
        mod.fill_kind("X", "confirm")


def test_fmt_lr(mod):
    assert [mod.fmt_lr(v) for v in (2.5e-4, 5e-4, 1e-3, 8e-3)] == ["2.5e-4", "5e-4", "1e-3", "8e-3"]


def test_lr_points_match_json(mod, res):
    pts = mod.lr_points(res)
    # 10 sweep rows x 3 endpoints + 3 paired large-n rows x 3 endpoints
    assert len(pts) == 3 * (5 + 5) + 3 * 3
    cm = mod.cell_map(res)
    for p in pts:
        e = cm[p["cell"]]["endpoints"][p["endpoint"]]
        assert p["mean"] == pytest.approx(e["pct"]["mean"], abs=1e-9)
        assert p["ci"] == pytest.approx(e["pct"]["t_ci"], abs=1e-9)
        assert p["label"] == e["label"]
    fills = {(p["cell"], p["endpoint"]): p["fill"] for p in pts}
    assert fills[("np.hopper.tis_gae.L4.c1.N", "undisc_auc")] == "filled"
    assert fills[("np.hopper.tis_gae.L4.c1.N", "det_final_return")] == "filled"  # [D]
    assert fills[("x3a.hopper.tis_gae.L4.c1.N.lr5e-4", "undisc_auc")] == "half"
    assert all(f == "open" for (c, _), f in fills.items() if c.startswith(("hsweep.", "lsweep.")))


def test_forest_rows_cover_large_n_cells(mod, res):
    ids = [cid for _, _, cells in mod.FOREST_ROWS for cid, _, _ in cells]
    cm = mod.cell_map(res)
    assert len(ids) == len(set(ids))
    large = {c["id"] for c in res["cells"] if c["eval_set"] == "confirm"}
    # an X4 cell with < 3 complete pairs (interim) is absent from the JSON and listed as not evaluable
    not_eval = {x["id"] for x in res.get("x4", {}).get("not_evaluable", [])}
    assert set(ids) - not_eval == large and set(ids) & not_eval <= set(mod.X4_IDS.values())
    for tier, _, cells in mod.FOREST_ROWS:
        for cid, _, _ in cells:
            if cid in cm:
                assert cm[cid]["label"] == tier


def test_curve_final_equals_json_final(mod, res):
    cm = mod.cell_map(res)
    c = cm["lsweep.lunar.tis_gae.L16.c1.N.lr4e-3"]  # 2 x 10 runs: cheap
    for arm in ("off", "on"):
        mc = mod.mean_curve(mod.cell_runs(c, arm))
        fin = c["endpoints"]["final_return"]["arms"][arm]
        assert mc["n"] == fin["n"] == 10
        assert mc["tags"][0] == "step0" and mc["tags"][-1] == "final"
        assert mc["mean"][-1] == pytest.approx(fin["mean"], rel=1e-9)
        assert mc["x"][0] == 0.0


def test_x4_points_match_json(mod, res):
    cm = mod.cell_map(res)
    pts = mod.x4_points(res)
    present = {t for t in ("H1", "H2", "H3") if mod.X4_IDS[t] in cm}
    assert {p["test"] for p in pts} == present and len(pts) == 3 * len(present)
    for p in pts:
        c = cm[p["cell"]]
        e = c["endpoints"][p["endpoint"]]
        assert p["mean"] == pytest.approx(e["pct"]["mean"], abs=1e-9) and p["label"] == "P"
        assert (p["lr"] is None) == (p["test"] == "H1")
        assert p["interim"] == res["x4"]["interim"]
    assert set(mod.X4_IDS.values()) >= {c["id"] for c in res["cells"] if c["group"] == "x4"}


def test_x4_curves_match_json(mod, res):
    A = res["x4"]["arms"]["L-off-4e-3"]
    if A["complete_valid"] < 2:
        pytest.skip("not enough complete X4 Lunar runs")
    mc = mod.mean_curve(mod.x4_arm_runs(res, "L-off-4e-3"))
    assert mc["n"] == A["complete_valid"] == A["endpoints"]["final_return"]["n"]
    assert mc["mean"][-1] == pytest.approx(A["endpoints"]["final_return"]["mean"], rel=1e-9)
    assert mc["tags"][0] == "step0" and mc["tags"][-1] == "final"


def test_x4_caption_block(mod, res):
    blk = mod.x4_caption_block(res)
    assert blk.startswith(mod.CAPTION_BEGIN) and blk.endswith(mod.CAPTION_END)
    assert ("INTERIM" in blk) == res["x4"]["interim"]
    cap = (ROOT / "results" / "consolidated" / "figures" / "captions.md").read_text()
    assert cap.count(mod.CAPTION_BEGIN) == 1 and cap.count(mod.CAPTION_END) == 1
