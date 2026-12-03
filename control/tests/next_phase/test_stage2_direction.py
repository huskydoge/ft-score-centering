"""Stage 2 direction diagnostic D (sc_rl.next_phase.stage2.direction).

(a) fidelity of the per-batch trainer replication on real pilot checkpoints: against
    diagnose.frozen_buffer_check, against the round's logged metrics, and against the next checkpoint's parameters;
(b) unbiasedness of the U-statistic / cross estimators and calibration of the jackknife SE on synthetic vectors;
(c) determinism and the npz round trip;
(d) a tiny smoke run on one Lunar and one Hopper pilot checkpoint (+ resume, refusal, summarize, CLI).

Pilot runs under results/next_phase/runs are read only.  Run with --basetemp pointing at a scratch directory.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from sc_rl.followup import diagnose as D
from sc_rl.followup.core import SlotEnvs, collect_batch
from sc_rl.next_phase.stage2 import direction as DI
from sc_rl.utils import read_json

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "next_phase" / "runs"
LUNAR = RUNS / "fu.pilot_stress.lunar.tis_gae.L16.c1.N.s0"
HOPPER = RUNS / "fu.pilot_stress.hopper.tis_gae.L4.c1.N.K16.s0"
VTRACE = RUNS / "fu.pilot_stress.hopper.vtrace.L4.c1.N.K16.s0"
needs_pilots = pytest.mark.skipif(not (LUNAR / "checkpoints" / "diag_050.pt").exists()
                                  or not (HOPPER / "checkpoints" / "diag_050.pt").exists(),
                                  reason="Stage 0 pilot checkpoints not present")
TOL = 1e-9


def rel(a, b):
    return abs(float(a) - float(b)) / max(abs(float(b)), 1e-300)


def logged_round(run_dir: Path, name: str) -> dict:
    for line in open(run_dir / "metrics.jsonl"):
        r = json.loads(line)
        if r.get("diag_checkpoint") == name:
            return r
    raise KeyError(name)


# ----------------------------------------------------------------------------
# (a) fidelity
# ----------------------------------------------------------------------------


@needs_pilots
@pytest.mark.parametrize("run_dir", [LUNAR, HOPPER], ids=["lunar", "hopper"])
def test_saved_batch_matches_frozen_buffer_check(run_dir):
    """Same batch, same Adam state, entropy off (frozen_buffer_check has none), same aux draws (Gaussian: its
    default_rng(7) draws with K = max(run K, 256))."""
    fb = D.frozen_buffer_check(run_dir, "diag_050")
    ctx = DI.load_context(run_dir, "diag_050")
    b = DI.saved_batch(ctx)
    N = ctx.saved["X"].shape[0]
    aux = None
    if not ctx.disc:
        k = max(int(ctx.cfg["aux_k"]), 256)
        assert fb["centre_k"] == k
        aux = torch.as_tensor(np.random.default_rng(7).standard_normal((N, k, ctx.actor.act_dim)))
    o = DI.behaviour_vectors(ctx, b, aux=aux, ent_coef=0.0)
    n = np.linalg.norm
    assert rel(n(o["a_off"]), fb["g_base_norm"]) < TOL
    assert rel(n(o["a_sc"]), fb["g_sc_norm"]) < TOL
    assert rel(n(o["c"]), fb["norm_mean_A_m"]) < TOL               # identity: ||g_base - g_SC|| = ||mean A m_w||
    assert fb["identity_rel_err"] < 1e-10
    assert rel(o["a_off"] @ o["a_sc"] / (n(o["a_off"]) * n(o["a_sc"])), fb["cos_base_sc"]) < TOL
    assert rel(n(o["step_off"]), fb["base_param_step_norm"]) < TOL
    assert rel(n(o["step_sc"]), fb["sc_param_step_norm"]) < TOL
    assert rel(n(o["step_sc"] - o["step_off"]), fb["step_param_diff_norm"]) < 1e-8
    assert o["scalars"]["scale_off"] == pytest.approx(fb["base_clip_scale"], rel=TOL)
    assert o["scalars"]["scale_sc"] == pytest.approx(fb["sc_clip_scale"], rel=TOL)


@needs_pilots
@pytest.mark.parametrize("run_dir", [LUNAR, HOPPER], ids=["lunar", "hopper"])
def test_saved_batch_matches_logged_round(run_dir):
    """With the run's entropy coefficient and (Gaussian) the run's OWN aux draws, restored from the checkpoint's
    saved 'aux' stream state, the replication reproduces that round's metrics.jsonl values.  The pilots are
    SC-off, so actor_grad_norm_raw / actor_step_norm are those of the off arm."""
    ctx = DI.load_context(run_dir, "diag_050")
    assert ctx.cfg["sc"] is False
    b = DI.saved_batch(ctx)
    N = ctx.saved["X"].shape[0]
    aux = None if ctx.disc else DI.run_aux_draws(ctx, N)
    s = DI.behaviour_vectors(ctx, b, aux=aux)["scalars"]
    m = logged_round(run_dir, "diag_050")
    assert m["learner_round"] == int(ctx.state["round"])
    pairs = (("main_norm", "main_grad_norm"), ("corr_norm", "center_grad_norm"), ("raw_off", "actor_grad_norm_raw"),
             ("ent_norm", "entropy_grad_norm"), ("step_off_norm", "actor_step_norm"), ("scale_off", "grad_clip_scale"),
             ("tail_mass", "tail_mass"), ("adv_raw_mean", "adv_raw_mean"), ("adv_raw_std", "adv_raw_std"),
             ("clip_fraction", "clip_fraction"), ("taken_tail_mass", "taken_tail_mass"))
    for mine, theirs in pairs:
        if m[theirs] == 0:
            assert s[mine] == 0, mine
        else:
            assert rel(s[mine], m[theirs]) < 1e-12, (mine, s[mine], m[theirs])
    assert s["n"] == m["batch_transitions"]


@pytest.mark.skipif(not (LUNAR / "checkpoints" / "diag_052.pt").exists(), reason="pilot checkpoints not present")
def test_off_step_equals_next_checkpoint_parameters():
    """In Lunar c1 N s0, diag_051 (round 109) and diag_052 (round 110) are consecutive rounds.  The SC-off step
    replicated on diag_051's saved batch is exactly the change the trainer applied."""
    ctx = DI.load_context(LUNAR, "diag_051")
    st2 = torch.load(LUNAR / "checkpoints" / "diag_052.pt", weights_only=False)
    assert int(st2["round"]) == int(ctx.state["round"]) + 1
    o = DI.behaviour_vectors(ctx, DI.saved_batch(ctx))
    old = torch.cat([p.detach().flatten() for p in ctx.actor.parameters()]).numpy()
    new = torch.cat([st2["actor"][k].flatten() for k, _ in ctx.actor.named_parameters()]).numpy()
    assert np.abs(old + o["step_off"] - new).max() < 1e-14
    assert np.abs(o["step_sc"] - o["step_off"]).max() > 1e-8           # the other arm really differs


@needs_pilots
def test_gs_is_lag0_trainer_surrogate():
    """On a batch collected from p itself, the trainer's SC-off actor gradient (rho = 1 up to the NumPy/torch
    forward difference, so w = min(rho, c) = 1 at c >= 1) equals gS: gS really is the lag-0 trainer surrogate."""
    ctx = DI.load_context(LUNAR, "diag_050")
    envs = SlotEnvs(ctx.cfg["env_id"], int(ctx.cfg["env_slots"]), int(ctx.cfg["horizon"]))
    rg = DI.side_rngs(99, ctx.run_id, "test", "onp")
    src = DI._SeedSource(rg["env"], "onp")
    b = DI.flat_episode_batch(collect_batch(envs, DI.learner_policy(ctx), 1500, src, rg["act"]))
    o = DI.onpolicy_vectors(ctx, b)
    t = DI.behaviour_vectors(ctx, b, ent_coef=0.0)
    assert np.linalg.norm(t["a_off"] - o["gS"]) / np.linalg.norm(o["gS"]) < 1e-9
    assert all(DI.SEED_RANGES["onp"][0] <= s < DI.SEED_RANGES["onp"][1] for s in src.seeds)


def test_reward_to_go():
    v = np.array([[True, True, True, False], [True, True, False, False]])
    r = np.array([[1.0, 2.0, 3.0, 9.0], [5.0, -1.0, 7.0, 7.0]])
    assert DI.reward_to_go({"valid": v, "reward": r}).tolist() == [6.0, 5.0, 3.0, 4.0, -1.0]


# ----------------------------------------------------------------------------
# (b) estimators on synthetic vectors
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("scale,G,lo,hi", [(1.0, 16, 0.9, 1.3), (0.0, 8, 1.0, 2.8)], ids=["signal", "pure_noise"])
def test_u_statistics_unbiased_and_jackknife_calibrated(scale, G, lo, hi):
    """Unbiased in both regimes.  The delete-one jackknife variance is about calibrated when the signal term
    dominates.  It is conservative (Efron-Stein upward bias of the degenerate term, about 2x variance) when the
    means are ~0, and never anti-conservative."""
    rng = np.random.default_rng(1)
    P, R = 10, 2500
    mu_x, mu_y = rng.standard_normal(P) * scale, rng.standard_normal(P) * scale
    mu_x2 = mu_x * 0.5 + rng.standard_normal(P) * 0.6 * scale
    est = {"sq": [], "same": [], "cross": []}
    jv = {"sq": [], "same": [], "cross": []}
    for _ in range(R):
        e1 = rng.standard_normal((G, P))
        X = mu_x + e1
        X2 = mu_x2 + 0.6 * e1 + 0.8 * rng.standard_normal((G, P))    # correlated with X within a group
        Y = mu_y + rng.standard_normal((G, P))
        for k, fn in (("sq", lambda i: DI.u_sq(X[i])), ("same", lambda i: DI.u_cross_same(X[i], X2[i])),
                      ("cross", lambda i: DI.cross_indep(X[i], Y[i]))):
            v, se, _ = DI.jackknife(fn, G)
            est[k].append(v)
            jv[k].append(se ** 2)
    truth = {"sq": mu_x @ mu_x, "same": mu_x @ mu_x2, "cross": mu_x @ mu_y}
    for k in est:
        a = np.array(est[k])
        mc_se = a.std(ddof=1) / math.sqrt(R)
        assert abs(a.mean() - truth[k]) < 4 * mc_se, (k, a.mean(), truth[k], mc_se)
        ratio = np.mean(jv[k]) / a.var(ddof=1)               # mean jackknife variance / true sampling variance
        assert lo < ratio < hi, (k, ratio)


def test_plugin_norm_is_biased_u_statistic_is_not():
    """The naive ||xbar||^2 is biased upward by tr Var(xbar) = P / G; the U-statistic removes exactly that."""
    rng = np.random.default_rng(4)
    G, P, R = 8, 10, 4000
    mu = rng.standard_normal(P) * 0.3
    X = mu + rng.standard_normal((R, G, P))
    plug = (X.mean(1) ** 2).sum(1)
    u = np.array([DI.u_sq(x) for x in X])
    assert plug.mean() - mu @ mu == pytest.approx(P / G, rel=0.1)
    assert abs(u.mean() - mu @ mu) < 4 * u.std(ddof=1) / math.sqrt(R)


def synthetic_groups(rng, G, P, mus, sd, per=2):
    beh = {k: mus[k] + sd * rng.standard_normal((G, P)) / math.sqrt(per) for k in DI.BEH_STORED}
    onp = {k: mus[k] + sd * rng.standard_normal((G, P)) / math.sqrt(per) for k in DI.ONP_STORED}
    return beh, onp


def test_analyze_groups_unbiased_and_calibrated():
    """Signal-dominated synthetic setting (the jackknife is conservative, up to ~2x variance, when noise
    dominates; see test_u_statistics_unbiased_and_jackknife_calibrated)."""
    rng = np.random.default_rng(2)
    G, P, R, sd, per = 16, 12, 400, 1.0, 2
    base = rng.standard_normal(P)
    mus = {"a_off": base, "c": 0.8 * rng.standard_normal(P), "step_off": 0.8 * base + 0.3 * rng.standard_normal(P),
           "gJ": base + 0.5 * rng.standard_normal(P), "gS": base + 0.2 * rng.standard_normal(P)}
    mus["step_sc"] = mus["step_off"] + 0.3 * mus["c"]
    d_step, a_sc = mus["step_sc"] - mus["step_off"], mus["a_off"] + mus["c"]
    truth = {"gain.diff.gJ": d_step @ mus["gJ"], "gain.off.gS": mus["step_off"] @ mus["gS"],
             "sqnorm.c": mus["c"] @ mus["c"], "sqnorm.a_sc": a_sc @ a_sc, "sqnorm.gJ": mus["gJ"] @ mus["gJ"],
             "noise.a_off": P * sd ** 2, "noise.c": P * sd ** 2, "noise.gS": P * sd ** 2,
             "noise.a_sc": 2 * P * sd ** 2}                    # a_sc = a_off + c with independent synthetic noise
    cos_true = {"cos.c.gJ": mus["c"] @ mus["gJ"] / np.linalg.norm(mus["c"]) / np.linalg.norm(mus["gJ"]),
                "cos.gS.gJ": mus["gS"] @ mus["gJ"] / np.linalg.norm(mus["gS"]) / np.linalg.norm(mus["gJ"])}
    rows = []
    for _ in range(R):
        beh, onp = synthetic_groups(rng, G, P, mus, sd, per)
        rows.append(DI.analyze_groups(beh, onp, per, per, side_se=False))
    for k, t in truth.items():
        a = np.array([r[k]["est"] for r in rows])
        mc_se = a.std(ddof=1) / math.sqrt(R)
        assert abs(a.mean() - t) < 4 * mc_se, (k, a.mean(), t, mc_se)
    for k in ("gain.diff.gJ", "sqnorm.c", "cos.c.gJ", "cos.gS.gJ", "gainn.diff.gJ", "dcos.a.gJ"):
        a = np.array([r[k]["est"] for r in rows])
        se2 = np.array([r[k]["se"] for r in rows]) ** 2
        ok = np.isfinite(a) & np.isfinite(se2)
        assert ok.mean() > 0.95, k
        ratio = se2[ok].mean() / a[ok].var(ddof=1)
        print(k, round(float(ratio), 3))
        assert 0.8 < ratio < 1.5, (k, ratio)                    # roughly calibrated, if anything conservative
    for k, t in cos_true.items():                               # ratio estimators: consistent, small bias here
        a = np.array([r[k]["est"] for r in rows])
        assert abs(np.nanmean(a) - t) < 0.05, (k, np.nanmean(a), t)


def test_noise_dominated_flag():
    rng = np.random.default_rng(3)
    G, P = 4, 50
    zero = {k: np.zeros(P) for k in ("a_off", "c", "step_off", "step_sc", "gJ", "gS")}
    zero["a_off"] = np.ones(P)
    zero["step_off"] = np.ones(P)
    zero["gS"] = np.ones(P)
    hits = 0
    for _ in range(20):
        beh, onp = synthetic_groups(rng, G, P, zero, 1.0)
        s = DI.analyze_groups(beh, onp, 2, 2)
        if s["sqnorm.c"]["est"] <= 0:
            hits += 1
            assert math.isnan(s["cos.c.gS"]["est"]) and s["cos.c.gS"]["flag"] == "noise_dominated"
            assert math.isnan(s["ratio.c.a_off"]["est"])
        assert s["cos.a_off.gS"]["flag"] in (None, "jackknife_undefined", "out_of_range")
    assert hits >= 3


def test_group_count_checks():
    with pytest.raises(DI.DirectionError):
        DI._check_counts(10, 12, 4)
    with pytest.raises(DI.DirectionError):
        DI._check_counts(4, 4, 2)
    DI._check_counts(6, 6, 3)


def test_parse_run_id():
    assert DI.parse_run_id("fu.np_A.lunar.tis_gae_sc.L16.c1.N.s300") == \
        {"block": "np_A", "cell": "lunar.tis_gae.L16.c1.N", "arm": "on", "seed": 300}
    assert DI.parse_run_id("fu.pilot_stress.hopper.tis_gae.L4.c1.N.K16.s2") == \
        {"block": "pilot_stress", "cell": "hopper.tis_gae.L4.c1.N.K16", "arm": "off", "seed": 2}


# ----------------------------------------------------------------------------
# (c) determinism, (d) smoke
# ----------------------------------------------------------------------------


def strip_timing(r: dict) -> dict:
    r = json.loads(json.dumps(r))
    r["settings"].pop("wall_seconds")
    r.pop("resumed", None)
    return r


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    out = tmp_path_factory.mktemp("direction_smoke")
    res = {"out": out}
    res["lunar"] = DI.direction_checkpoint(LUNAR, "diag_050", 6, 6, 3, seed=0, include_is=True, out_dir=out)
    res["lunar2"] = DI.direction_checkpoint(LUNAR, "diag_050", 6, 6, 3, seed=0, include_is=True,
                                            out_dir=out / "again")
    res["hopper"] = DI.direction_checkpoint(HOPPER, "diag_050", 6, 6, 3, seed=0, out_dir=out)
    return res


@needs_pilots
def test_determinism_and_npz_roundtrip(smoke):
    a, b = strip_timing(read_json(DI.out_paths(smoke["out"], LUNAR.name, "diag_050")[0])), \
        strip_timing(read_json(DI.out_paths(smoke["out"] / "again", LUNAR.name, "diag_050")[0]))
    assert a == b                                                     # same seed -> identical numbers
    for run in (LUNAR, HOPPER):
        jp, npz = DI.out_paths(smoke["out"], run.name, "diag_050")
        redo = json.loads(json.dumps(DI.reanalyze_npz(npz), default=float))
        saved = read_json(jp)["stats"]
        for k, v in saved.items():
            for f in ("est", "se", "z"):
                x, y = v[f], redo[k][f]
                if isinstance(x, str) or (isinstance(y, float) and math.isnan(y)):
                    assert x == "nan" and math.isnan(y), (k, f)
                else:
                    assert x == y, (k, f)


@needs_pilots
def test_seed_changes_streams(smoke):
    """Different seed / side / checkpoint -> different streams; sides never share an env seed."""
    z = np.load(DI.out_paths(smoke["out"], LUNAR.name, "diag_050")[1])
    assert not set(z["beh_env_seeds"].tolist()) & set(z["onp_env_seeds"].tolist())
    s0 = DI._SeedSource(DI.side_rngs(0, LUNAR.name, "diag_050", "beh")["env"], "beh")
    assert s0()[0] == int(z["beh_env_seeds"][0])
    for args in ((1, LUNAR.name, "diag_050", "beh"), (0, LUNAR.name, "diag_090", "beh"),
                 (0, HOPPER.name, "diag_050", "beh")):
        assert DI._SeedSource(DI.side_rngs(*args)["env"], "beh")()[0] != int(z["beh_env_seeds"][0])


@needs_pilots
@pytest.mark.parametrize("key", ["lunar", "hopper"])
def test_smoke_outputs(smoke, key):
    r = smoke[key]
    run = LUNAR if key == "lunar" else HOPPER
    s, st = r["stats"], r["settings"]
    assert r["format"] == DI.FORMAT and r["run_id"] == run.name and r["name"] == "diag_050"
    assert st["beh_batches"] == 6 and st["onp_batches"] == 6 and st["groups"] == 3 and st["per_group_beh"] == 2
    assert st["followup_code_hash"] == read_json(run / "manifest.json")["code_hash"]
    assert st["config_hash"] == read_json(run / "manifest.json")["config_hash"]
    assert st["realized_lag"] == st["requested_lag"] and st["round"] > 0
    assert st["env_steps_used"]["beh"] >= 6 * st["batch_target_transitions"]
    assert st["env_steps_used"]["onp"] >= 6 * st["batch_target_transitions"]
    assert st["K"] == (None if key == "lunar" else 16)
    for k in ("cos.c.gJ", "cos.c.gS", "cos.a_off.gJ", "cos.a_sc.gJ", "cos.step_off.gJ", "cos.step_sc.gJ",
              "gain.off.gJ", "gain.sc.gJ", "gain.diff.gJ", "gainn.diff.gJ", "gainn.diff.gS", "dcos.a.gJ",
              "cos.gS.gJ", "ratio.c.a_off", "cos.c.a_off", "noise.a_off", "noise.a_sc", "noise_ratio.a_sc.a_off"):
        assert k in s, k
    for k in ("ratio.c.a_off", "noise.a_off", "noise.a_sc", "sqnorm.a_off", "gain.diff.gJ"):
        assert math.isfinite(float(s[k]["est"])), k
    assert 0 < r["behaviour"]["tail_mass"]["mean"] < 1
    assert r["behaviour"]["transitions"]["mean"] >= st["batch_target_transitions"]
    assert r["onpolicy"]["episodes"]["mean"] == r["onpolicy"]["Ebar"]
    z = np.load(DI.out_paths(smoke["out"], run.name, "diag_050")[1])
    P = st["n_params"]
    assert z["beh__a_off"].shape == (3, P) and z["onp__gJ"].shape == (3, P)
    lo_b, hi_b = DI.SEED_RANGES["beh"]
    lo_o, hi_o = DI.SEED_RANGES["onp"]
    assert ((z["beh_env_seeds"] >= lo_b) & (z["beh_env_seeds"] < hi_b)).all()
    assert ((z["onp_env_seeds"] >= lo_o) & (z["onp_env_seeds"] < hi_o)).all()
    if key == "lunar":
        assert "cos.a_is.gJ" in s and "beh__a_is" in z.files


@needs_pilots
def test_resume_and_settings_guard(smoke):
    r = DI.direction_checkpoint(LUNAR, "diag_050", 6, 6, 3, seed=0, include_is=True, out_dir=smoke["out"])
    assert r.get("resumed") is True
    with pytest.raises(DI.DirectionError):
        DI.direction_checkpoint(LUNAR, "diag_050", 6, 6, 3, seed=5, include_is=True, out_dir=smoke["out"])
    row = DI.run_job(str(LUNAR), "diag_050", str(smoke["out"]), 6, 6, 3, None, 0, True)
    assert row["skip"] == "exists"


def test_refuses_non_tis_gae(tmp_path):
    if not (VTRACE / "manifest.json").exists():
        pytest.skip("vtrace pilot not present")
    with pytest.raises(DI.DirectionError, match="tis_gae only"):
        DI.load_context(VTRACE, "diag_050")
    row = DI.run_job(str(VTRACE), "diag_050", str(tmp_path), 3, 3, 3, None, 0, False)
    assert row["skip"].startswith("refused") and not any(tmp_path.iterdir())


@needs_pilots
def test_summarize_and_cli(smoke, tmp_path):
    rows = [read_json(p) for p in sorted(Path(smoke["out"]).glob("*/*.json"))]
    summ = DI.summarize(rows, n_boot=200)
    assert set(summ["cells"]) == {"lunar.tis_gae.L16.c1.N|off", "hopper.tis_gae.L4.c1.N.K16|off"}
    e = summ["cells"]["lunar.tis_gae.L16.c1.N|off"]["stats"]["ratio.c.a_off"]
    assert e["n"] == 1 and e["seed_t_ci95"] is None and e["seed_boot_pct95_descriptive"] is None and e["n_pos"] == 1
    assert e["stacked"]["est"] == pytest.approx(e["mean"], rel=1e-12)          # one checkpoint: stacked = itself
    assert "seed_boot_ci95" not in e
    spec = importlib.util.spec_from_file_location("direction_cli", ROOT / "scripts" / "next_phase" / "direction.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    ids = tmp_path / "ids.txt"
    ids.write_text(f"{LUNAR.name}\n")
    assert cli.main(["run", "--run-ids", str(ids), "--names", "diag_050", "--beh-batches", "6", "--onp-batches", "6",
                     "--groups", "3", "--include-is", "--out-dir", str(smoke["out"])]) == 0       # resumed: no work
    out = tmp_path / "summary.json"
    assert cli.main(["summarize", "--in-dir", str(smoke["out"]), "--out", str(out), "--n-boot", "100"]) == 0
    assert read_json(out)["format"] == DI.FORMAT + "_summary"
    assert os.environ.get("OMP_NUM_THREADS") == "1"


# ----------------------------------------------------------------------------
# review fixes: t reference, out-of-range cosines, Ebar in the jackknife, effective-K resume, pooling
# ----------------------------------------------------------------------------


def test_df_and_t_pvalue():
    """z is referred to t_{G-1}: each entry carries df = G - 1 and the two-sided t p-value."""
    from scipy import stats as sps
    rng = np.random.default_rng(11)
    G, P = 16, 8
    mus = {k: rng.standard_normal(P) for k in DI.BEH_STORED + DI.ONP_STORED}
    beh, onp = synthetic_groups(rng, G, P, mus, 1.0)
    s = DI.analyze_groups(beh, onp, 2, 2, side_se=False)
    for k, v in s.items():
        assert v["df"] == G - 1, k
        if math.isfinite(v["z"]):
            assert v["p"] == pytest.approx(2 * sps.t.sf(abs(v["z"]), G - 1), rel=1e-12), k
        else:
            assert math.isnan(v["p"]), k
    assert DI.t_crit(15) == pytest.approx(2.1314, abs=1e-4) and DI.t_crit(31) == pytest.approx(2.0395, abs=1e-4)
    assert DI.t_pvalue(2.0, 15) == pytest.approx(0.0639, abs=1e-4)


def test_out_of_range_cosine_flagged_and_kept():
    """A cosine of U-statistics above 1 (denominator underestimated) keeps its raw value and is flagged."""
    rng = np.random.default_rng(12)
    G, P = 4, 30
    mus = {k: np.zeros(P) for k in DI.BEH_STORED + DI.ONP_STORED}
    mus["a_off"] = np.ones(P) * 0.3
    mus["gS"] = np.ones(P) * 0.3
    seen = 0
    for _ in range(200):
        beh, onp = synthetic_groups(rng, G, P, mus, 1.0)
        v = DI.analyze_groups(beh, onp, 2, 2, side_se=False)["cos.a_off.gS"]
        if math.isfinite(v["est"]) and abs(v["est"]) > 1:
            seen += 1
            assert v["flag"] in ("out_of_range", "jackknife_undefined"), v
        elif math.isfinite(v["est"]):
            assert v["flag"] in (None, "jackknife_undefined"), v
    assert seen >= 5


def test_ebar_jackknife_exact_loo_and_invariance():
    """With onp_episodes the full-sample estimates are bit-identical; scale-free gJ statistics (cos, proj,
    gainn) have the same SE; raw-scale gJ quantities recompute Ebar from the kept groups (brute-force LOO)."""
    rng = np.random.default_rng(13)
    G, P = 8, 10
    mus = {k: rng.standard_normal(P) for k in DI.BEH_STORED + DI.ONP_STORED}
    beh, onp = synthetic_groups(rng, G, P, mus, 0.7)
    n = 9 * np.exp(0.4 * rng.standard_normal(G))
    gJ_sum = onp["gJ"] * n[:, None]                                    # per-group episode sums
    onp = {"gJ": gJ_sum / n.mean(), "gS": onp["gS"]}
    a = DI.analyze_groups(beh, onp, 2, 2, side_se=False)
    b = DI.analyze_groups(beh, onp, 2, 2, side_se=False, onp_episodes=n)
    for k in a:
        assert (a[k]["est"] == b[k]["est"]) or (math.isnan(a[k]["est"]) and math.isnan(b[k]["est"])), k
        if k.split(".")[0] in ("cos", "dcos", "proj", "gainn") or "gJ" not in k:
            assert a[k]["se"] == pytest.approx(b[k]["se"], rel=1e-9, nan_ok=True), k
    assert abs(a["sqnorm.gJ"]["se"] / b["sqnorm.gJ"]["se"] - 1) > 1e-3       # Ebar variability now included
    loo = []
    for g in range(G):
        keep = np.delete(np.arange(G), g)
        loo.append(DI.u_sq(gJ_sum[keep] / n[keep].mean()))
    loo = np.array(loo)
    se = math.sqrt((G - 1) / G * ((loo - loo.mean()) ** 2).sum())
    assert b["sqnorm.gJ"]["se"] == pytest.approx(se, rel=1e-10)
    assert b["sqnorm.gJ"]["est"] == pytest.approx(DI.u_sq(gJ_sum / n.mean()), rel=1e-12)
    with pytest.raises(DI.DirectionError):
        DI.analyze_groups(beh, onp, 2, 2, side_se=False, onp_episodes=n[:-1])


def test_ebar_jackknife_calibrated():
    """Episode sums proportional to the episode count (the Wald structure): the jackknife with Ebar recomputed is
    calibrated; holding Ebar fixed misstates the variance of the raw-scale statistics."""
    rng = np.random.default_rng(5)
    G, P, R = 16, 6, 800
    mu, mux = rng.standard_normal(P), rng.standard_normal(P)
    est, jv, jf = {"sq": [], "dot": []}, {"sq": [], "dot": []}, {"sq": [], "dot": []}
    for _ in range(R):
        n = 9 * np.exp(0.35 * rng.standard_normal(G))
        S = n[:, None] * mu + 0.5 * np.sqrt(n)[:, None] * rng.standard_normal((G, P))
        vecs = {("beh", "x"): mux + rng.standard_normal((G, P)), ("onp", "gJ"): S / n.mean()}
        for tag, gm in (("e", DI._Gram(vecs, n, (("onp", "gJ"),))), ("f", DI._Gram(vecs))):
            for k, fn in (("sq", lambda i: gm.sq(("onp", "gJ"), i)),
                          ("dot", lambda i: gm.dot(("beh", "x"), ("onp", "gJ"), i))):
                v, se, _ = DI._jack_sides(fn, G, "both")
                (jv if tag == "e" else jf)[k].append(se ** 2)
                if tag == "e":
                    est[k].append(v)
    for k in est:
        var = np.var(est[k], ddof=1)
        assert 0.8 < np.mean(jv[k]) / var < 1.25, (k, np.mean(jv[k]) / var)
    assert np.mean(jf["sq"]) / np.var(est["sq"], ddof=1) > 3


def _fake(run_id, name, stats):
    return {"format": DI.FORMAT, "run_id": run_id, "name": name,
            "stats": {k: {"est": v, "se": 1.0, "z": v, "p": 0.5, "flag": None} if not isinstance(v, dict) else v
                      for k, v in stats.items()}}


def test_summarize_t_interval_and_stacked():
    """seed_t_ci95 is the t interval over seed means; the percentile bootstrap is relabelled descriptive;
    `stacked` pools numerators and denominators over ALL checkpoints, including a noise-dominated one."""
    from scipy import stats as sps
    rows, parts = [], []
    rng = np.random.default_rng(14)
    for seed in (300, 301, 302):
        for name in ("diag_050", "diag_090"):
            d, a, b = rng.normal(1, 0.5), rng.uniform(1, 2), rng.uniform(1, 2)
            if seed == 301 and name == "diag_090":
                b = -0.3                                               # noise-dominated checkpoint
            parts.append((seed, d, a, b))
            cos = {"est": d / math.sqrt(a * b), "se": 0.1, "z": 3.0, "p": 0.01, "flag": None} if b > 0 else \
                {"est": float("nan"), "se": float("nan"), "z": float("nan"), "p": float("nan"),
                 "flag": "noise_dominated"}
            rows.append(_fake(f"fu.np_A.lunar.tis_gae.L16.c1.N.s{seed}", name,
                              {"cos.c.gJ": cos, "dot.c.gJ": d, "sqnorm.c": a, "sqnorm.gJ": b}))
    e = DI.summarize(rows, n_boot=500)["cells"]["lunar.tis_gae.L16.c1.N|off"]["stats"]["cos.c.gJ"]
    assert e["n"] == 5 and e["n_total"] == 6 and e["n_nonfinite"] == 1 and e["conditional_on_finite"]
    assert e["flag_counts"] == {"noise_dominated": 1} and e["n_out_of_range"] == 0
    sm = np.array([np.mean([d / math.sqrt(a * b) for s, d, a, b in parts if s == seed and b > 0])
                   for seed in (300, 301, 302)])
    h = sps.t.ppf(0.975, 2) * sm.std(ddof=1) / math.sqrt(3)
    assert e["seed_t_ci95"] == pytest.approx([sm.mean() - h, sm.mean() + h], rel=1e-12) and e["seed_t_df"] == 2
    lo, hi = e["seed_boot_pct95_descriptive"]
    assert sm.min() - 1e-12 <= lo <= hi <= sm.max() + 1e-12                 # can never leave [min, max]
    st = e["stacked"]
    D_, A_, B_ = (sum(p[i] for p in parts) for i in (1, 2, 3))
    assert st["est"] == pytest.approx(D_ / math.sqrt(A_ * B_), rel=1e-12) and st["n_checkpoints"] == 6
    S = np.array([[sum(p[i] for p in parts if p[0] == seed) for i in (1, 2, 3)] for seed in (300, 301, 302)])
    loo = np.array([(S.sum(0) - S[j])[0] / math.sqrt((S.sum(0) - S[j])[1] * (S.sum(0) - S[j])[2]) for j in range(3)])
    se = math.sqrt(2 / 3 * ((loo - loo.mean()) ** 2).sum())
    assert st["seed_jack_se"] == pytest.approx(se, rel=1e-10)
    assert st["seed_jack_t_ci95"] == pytest.approx([st["est"] - sps.t.ppf(0.975, 2) * se,
                                                     st["est"] + sps.t.ppf(0.975, 2) * se], rel=1e-10)
    # all-negative pooled denominator: stacked undefined, never a selected mean
    bad = [_fake("fu.np_A.lunar.tis_gae.L16.c1.N.s300", "diag_050",
                 {"cos.c.gJ": {"est": float("nan"), "se": float("nan"), "z": float("nan"), "p": float("nan"),
                               "flag": "noise_dominated"}, "dot.c.gJ": 1.0, "sqnorm.c": 1.0, "sqnorm.gJ": -1.0})]
    e2 = DI.summarize(bad, n_boot=10)["cells"]["lunar.tis_gae.L16.c1.N|off"]["stats"]["cos.c.gJ"]
    assert e2["n"] == 0 and e2["stacked"]["defined"] is False and "mean" not in e2


def test_summarize_t_interval_coverage_three_seeds():
    """With 3 normal seed means the t interval covers ~95 %; the percentile bootstrap ~75 % (descriptive)."""
    rng = np.random.default_rng(15)
    R, cov_t, cov_b = 600, 0, 0
    for _ in range(R):
        rows = [_fake(f"fu.np_A.lunar.tis_gae.L16.c1.N.s{300 + i}", "diag_050",
                      {"cos.c.gJ": float(rng.standard_normal())}) for i in range(3)]
        e = DI.summarize(rows, n_boot=200, boot_seed=int(rng.integers(1 << 30)))["cells"][
            "lunar.tis_gae.L16.c1.N|off"]["stats"]["cos.c.gJ"]
        cov_t += e["seed_t_ci95"][0] <= 0 <= e["seed_t_ci95"][1]
        cov_b += e["seed_boot_pct95_descriptive"][0] <= 0 <= e["seed_boot_pct95_descriptive"][1]
    assert 0.92 < cov_t / R < 0.98 and cov_b / R < 0.82, (cov_t / R, cov_b / R)


@needs_pilots
def test_stacked_components_exist_for_every_pooled_key(smoke):
    """Every pooled ratio statistic of a real result has a stacked definition whose components are present."""
    s = smoke["lunar"]["stats"]
    pooled = [k for k in s if k.startswith(DI.POOL_PREFIXES)]
    assert pooled
    for k in pooled:
        comps, fn = DI.stacked_def(k)
        assert all(c in s for c in comps), (k, comps)
        val = float(fn({c: np.float64(s[c]["est"]) for c in comps}))
        if math.isfinite(float(s[k]["est"])):
            assert val == pytest.approx(float(s[k]["est"]), rel=1e-9, abs=1e-12), k     # one checkpoint: identical


@needs_pilots
def test_resume_compares_effective_K(smoke, tmp_path):
    """K is ignored for categorical runs (an explicit --K resumes), and for Gaussian runs the resume check
    compares the effective K (None = the run's aux_k)."""
    out = smoke["out"]
    assert DI.direction_checkpoint(LUNAR, "diag_050", 6, 6, 3, K=64, seed=0, include_is=True,
                                   out_dir=out).get("resumed") is True
    assert DI.direction_checkpoint(HOPPER, "diag_050", 6, 6, 3, K=16, seed=0, out_dir=out).get("resumed") is True
    with pytest.raises(DI.DirectionError, match="other settings"):
        DI.direction_checkpoint(HOPPER, "diag_050", 6, 6, 3, K=64, seed=0, out_dir=out)
    jp, _ = DI.out_paths(out, HOPPER.name, "diag_050")
    alt = DI.out_paths(tmp_path, HOPPER.name, "diag_050")[0]
    alt.parent.mkdir(parents=True)
    r = read_json(jp)
    r["settings"]["K"] = 64                                         # as if computed with --K 64
    alt.write_text(json.dumps(r))
    with pytest.raises(DI.DirectionError, match="other settings"):
        DI.direction_checkpoint(HOPPER, "diag_050", 6, 6, 3, K=None, seed=0, out_dir=tmp_path)
    assert DI.direction_checkpoint(HOPPER, "diag_050", 6, 6, 3, K=64, seed=0, out_dir=tmp_path)["resumed"] is True
    r["format"] = "np_stage2_direction_v1"
    alt.write_text(json.dumps(r))
    with pytest.raises(DI.DirectionError, match="format"):
        DI.direction_checkpoint(HOPPER, "diag_050", 6, 6, 3, K=64, seed=0, out_dir=tmp_path)
