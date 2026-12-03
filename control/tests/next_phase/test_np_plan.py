"""Next-phase driver: seed specs, pilot / confirm planning, gate rules, the episode U-statistic, paired statistics,
and the freeze / verify round trip (no env steps except where a test says so)."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from sc_rl.followup.config import resolve_config
from sc_rl.followup.schedule import PAIRED_BLOCKS, pair_key
from sc_rl.next_phase import drift as DR
from sc_rl.next_phase import gates as G
from sc_rl.next_phase import plan as P
from sc_rl.next_phase import stats as ST
from sc_rl.utils import read_json, write_json

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def M():
    return P.load_np_matrix(P.CONFIGS / "experiment_matrix.yaml")


@pytest.fixture(scope="module")
def res():
    src = read_json(P.FOLLOWUP_RESOLUTIONS)                                      # what ensure_resolutions writes
    return {"actor_lr": src["actor_lr"], "eval_len": src["eval_len"]}


def synthetic_resolved(M, W="D1", K=64, overrides=None) -> dict:
    """Everything passes: c = 1 cap 1, W = `W` passed, every pilot G1 row passes, K for every Gaussian cell."""
    lags = M["next_phase"]["lags"]
    tasks = {t: {"c1_cap": 1.0, "c1_status": "pass", "c1_exploratory": False, "fallback_required": False, "W": W,
                 "W_passed": True, "W_status": "pass"} for t in lags}
    g1 = {r.extra["key"]: {"state": "pass", "gated": True} for r in P.pilot_plan(M, {}, tuple(lags))}
    Kd = {}
    for algo, lag, cap in (("tis_gae", 4, 1.0), ("tis_gae", 4, 1.5), ("tis_gae", 4, 2.0), ("tis_gae", 16, 2.0),
                           ("vtrace", 4, 1.0)):
        Kd[P.k_key("hopper", algo, lag, cap)] = {"K": K, "flagged": False, "status": "satisfied"}
    out = {"tasks": tasks, "g1": g1, "K": Kd}
    for path, v in (overrides or {}).items():
        d = out
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = v
    return out


# ----------------------------------------------------------------------------
# seeds and pilots
# ----------------------------------------------------------------------------


def test_seed_expansion(M):
    assert P.expand_seeds({"start": 300, "n": 3}) == [300, 301, 302]
    assert P.expand_seeds([0, 1, 2]) == [0, 1, 2]
    assert P.expand_seeds(7) == [7]
    with pytest.raises(ValueError):
        P.expand_seeds({"start": 1})
    assert P.seeds_of(M, "np_B_primary") == list(range(300, 500))
    assert P.seeds_of(M, "np_A") == list(range(300, 380))
    assert P.seeds_of(M, "np_C")[-1] == 329 and len(P.seeds_of(M, "np_V")) == 40
    assert P.seeds_of(M, "pilot") == [0, 1, 2]


def test_pilot_plan(M, res):
    runs = P.pilot_plan(M, res)
    ids = [r.spec.run_id for r in runs]
    assert len(runs) == 45 and len(set(ids)) == 45
    assert all(not r.skip_reason for r in runs)
    assert all(r.spec.block == r.budget_block == "pilot_stress" for r in runs)
    assert all(not M["methods"][r.spec.method].get("sc") for r in runs)          # SC-off only
    assert {r.spec.seed for r in runs} == {0, 1, 2}
    count = lambda pred: sum(1 for r in runs if pred(r))  # noqa: E731
    assert count(lambda r: r.spec.task == "lunar") == 24
    assert count(lambda r: r.spec.task == "hopper" and r.spec.lag == 4 and r.spec.method == "tis_gae") == 15
    assert count(lambda r: r.spec.task == "hopper" and r.spec.lag == 16) == 3
    assert count(lambda r: r.spec.method == "vtrace") == 3
    pl = M["next_phase"]["pilots"]
    by = {r.spec.run_id: r for r in runs}
    r = by["fu.pilot_stress.lunar.tis_gae.L16.c2.D1.s1"]
    assert r.spec.overrides == {**M["next_phase"]["critic_levels"]["D1"], "tis_cap": 2.0,
                                "diag_fractions": pl["diag_fractions"], "eval": M["pilot"]["pilot_eval"]}
    assert r.nominal == M["tasks"]["lunar"]["pilot_steps"]
    z = by["fu.pilot_stress.hopper.tis_gae.L4.c1.Z.K16.s0"].spec.overrides
    assert z["baseline"] == "constant" and z["gae_lambda"] == 1.0 and z["aux_k"] == 16 and z["tis_cap"] == 1.0
    v = by["fu.pilot_stress.hopper.vtrace.L4.c1.N.K16.s2"]
    assert "tis_cap" not in v.spec.overrides and v.spec.overrides["aux_k"] == 16
    cfg = resolve_config(M, v.spec, res)
    assert cfg["pg_rho_bar"] == 1.0 and cfg["aux_k"] == 16 and cfg["diag_fractions"] == pl["diag_fractions"]
    assert cfg["tuning_eval_seeds"] is True
    assert cfg["eval_env_seeds"][0] == 700_000_000 + 1_000_000 * 1 + 500_000 and len(cfg["eval_env_seeds"]) == 10
    assert all(resolve_config(M, x.spec, res)["tuning_eval_seeds"] for x in runs)
    assert "pilot_stress" not in PAIRED_BLOCKS                                     # pilots run as singles
    fb = [x for x in P.pilot_plan(M, res, ("lunar",)) if x.extra["fallback"]]
    assert sorted(x.spec.run_id for x in fb if x.spec.seed == 0) == sorted(
        f"fu.pilot_stress.lunar.tis_gae.L16.c1.5.{lv}.s0" for lv in ("N", "D1", "D2", "Z"))
    assert all(x.spec.overrides["tis_cap"] == 1.5 and x.extra["nominal_c"] == 1 for x in fb)


# ----------------------------------------------------------------------------
# confirmatory plan
# ----------------------------------------------------------------------------


def _groups(runs):
    """The executor's grouping of consecutive runs with equal pair_key."""
    groups = []
    for r in runs:
        if groups and pair_key(groups[-1][0]) == pair_key(r) and pair_key(r)[0] != "single":
            groups[-1].append(r)
        else:
            groups.append([r])
    return groups


def test_confirm_plan_all_confirmatory(M, res):
    cells = P.cell_table(M, synthetic_resolved(M, W="D2", K=64))
    runs = P.confirm_plan(M, res, cells)
    s = P.plan_summary(runs)
    assert s["by_block"] == {"np_A": 960, "np_B": 1000, "np_C": 60, "np_V": 160}
    assert s["by_cell"]["hopper.tis_gae.L4.c1.N"] == 400 and s["by_cell"]["hopper.tis_gae.L4.c2.N"] == 200
    assert all(s["by_cell"][f"lunar.tis_gae.L16.{c}"] == 160 for c in ("c1.N", "c1.W", "c1.Z", "c2.N", "c2.W", "c2.Z"))
    assert s["by_cell"]["hopper.tis_gae.L16.c2.N"] == 60
    assert s["by_cell"]["lunar.vtrace.L16.c1.N"] == s["by_cell"]["hopper.vtrace.L4.c1.N"] == 80
    assert all(c["label"] == "confirmatory" for c in cells)
    assert len({r.spec.run_id for r in runs}) == len(runs) == 2180
    assert all(np.diff([r.priority for r in runs]) >= 0)
    for g in _groups(runs):                                       # every pair adjacent, identical overrides
        assert len(g) == 2
        a, b = g
        assert a.spec.overrides == b.spec.overrides and a.spec.seed == b.spec.seed and a.extra["cell"] == b.extra["cell"]
        assert (a.extra["arm"], b.extra["arm"]) == ("off", "on")
        assert M["methods"][b.spec.method]["sc"] and not M["methods"][a.spec.method]["sc"]
    by = {r.spec.run_id: r for r in runs}
    w = by["fu.np_A.lunar.tis_gae_sc.L16.c1.D2.s300"]
    assert w.spec.overrides == {**M["next_phase"]["critic_levels"]["D2"], "tis_cap": 1.0}
    assert by["fu.np_A.lunar.tis_gae.L16.c2.Z.s379"].spec.overrides["baseline"] == "constant"
    assert "fu.np_B.hopper.tis_gae.L4.c1.N.K64.s499" in by and "fu.np_B.hopper.tis_gae.L4.c1.D2.K64.s399" in by
    assert "fu.np_B.hopper.tis_gae.L4.c1.D2.K64.s400" not in by                   # W / Z / c2 cells: n = 100
    assert by["fu.np_C.hopper.tis_gae_sc.L16.c2.N.K64.s329"].spec.overrides == {"tis_cap": 2.0, "aux_k": 64}
    hv = by["fu.np_V.hopper.vtrace_sc.L4.c1.N.K64.s339"]
    assert hv.spec.overrides == {"aux_k": 64}
    assert by["fu.np_V.lunar.vtrace.L16.c1.N.s300"].spec.overrides == {}
    assert all((".K" in r.spec.run_id) == (r.spec.task == "hopper") for r in runs)
    cfg = resolve_config(M, hv.spec, res)
    assert cfg["aux_k"] == 64 and not cfg["tuning_eval_seeds"] and cfg["diag_fractions"] == [0.1, 0.5, 0.9]
    assert resolve_config(M, w.spec, res)["critic_epochs"] == 0
    fam = P.families(M, cells)
    assert fam["F1"]["holm_size"] == 2 and fam["F2"]["holm_size"] == 6 and fam["F3"]["holm_size"] == 11
    h = [e for e in fam["F2"]["members"] if e["task"] == "hopper"]
    assert all(e["seeds"] == list(range(300, 400)) for e in h)
    # priority order: the F1 cells of both tasks come first, seed by seed
    first = runs[:4]
    assert [r.extra["cell"] for r in first] == ["hopper.tis_gae.L4.c1.N"] * 2 + ["lunar.tis_gae.L16.c1.N"] * 2
    assert {r.spec.seed for r in first} == {300}


def test_cell_labels_after_gate_failures(M, res):
    rz = synthetic_resolved(M, K=256, overrides={
        ("tasks", "lunar", "c1_cap"): 1.5, ("tasks", "lunar", "c1_status"): "fallback_fail",
        ("tasks", "lunar", "c1_exploratory"): True,
        ("tasks", "hopper", "W_passed"): False, ("tasks", "hopper", "W_status"): "none_passed",
        ("g1", P.pilot_key("lunar", "tis_gae", 16, 2.0, "Z")): {"state": "fail", "gated": True}})
    cells = {c["cell"]: c for c in P.cell_table(M, rz)}
    for k in ("c1.N", "c1.W", "c1.Z"):
        assert cells[f"lunar.tis_gae.L16.{k}"]["label"] == "exploratory" and cells[f"lunar.tis_gae.L16.{k}"]["cap"] == 1.5
    assert cells["lunar.tis_gae.L16.c2.N"]["label"] == "confirmatory" and cells["lunar.tis_gae.L16.c2.N"]["cap"] == 2.0
    assert cells["lunar.tis_gae.L16.c2.W"]["label"] == "confirmatory"
    assert cells["lunar.tis_gae.L16.c2.Z"]["label"] == "exploratory"
    assert cells["hopper.tis_gae.L4.c1.W"]["label"] == "exploratory" and cells["hopper.tis_gae.L4.c1.W"]["level"] == "D1"
    assert cells["hopper.tis_gae.L4.c1.N"]["label"] == "confirmatory" and cells["lunar.vtrace.L16.c1.N"]["cap"] == 1.0
    fam = P.families(M, list(cells.values()))
    assert fam["F1"]["members"] == ["hopper.tis_gae.L4.c1.N"]
    assert fam["F2"]["holm_size"] == 2                    # hopper: (1,Z)-(1,N), (1,N)-(2,N)
    assert fam["F3"]["holm_size"] == 11 - 4               # lunar (1,W) (1,Z) (2,Z), hopper (1,W) excluded
    runs = P.confirm_plan(M, res, list(cells.values()))
    ids = {r.spec.run_id for r in runs}
    assert "fu.np_A.lunar.tis_gae.L16.c1.5.N.s300" in ids and "fu.np_A.lunar.tis_gae.L16.c2.N.s300" in ids
    assert "fu.np_B.hopper.tis_gae.L4.c1.N.K256.s300" in ids
    with pytest.raises(ValueError):                       # a pending gate cannot be planned
        P.cell_table(M, synthetic_resolved(M, overrides={("tasks", "lunar", "c1_status"): "fallback_pending"}))


# ----------------------------------------------------------------------------
# gate rules
# ----------------------------------------------------------------------------


def test_g1_thresholds_and_fallback(M):
    th = G.thresholds(M, "lunar")
    assert th["normal"] == pytest.approx(-91.4, abs=0.1) and th["weak"] == pytest.approx(-140.4, abs=0.1)  # DESIGN rounds
    th = G.thresholds(M, "hopper")
    assert th["normal"] == pytest.approx(499.5, abs=0.05) and th["weak"] == pytest.approx(257.5, abs=0.05)
    ex = lambda **k: {"task": "lunar", "algo": "tis_gae", "lag": 16, "level": "N", "nominal_c": 1, **k}  # noqa: E731
    assert G.g1_rule(M, ex()) == "normal" and G.g1_rule(M, ex(level="Z", nominal_c=2)) == "weak"
    assert G.g1_rule(M, ex(nominal_c=2)) is None and G.g1_rule(M, ex(algo="vtrace")) is None
    assert G.g1_rule(M, ex(task="hopper", lag=16, nominal_c=2)) is None
    k1, k15 = P.pilot_key("lunar", "tis_gae", 16, 1.0, "N"), P.pilot_key("lunar", "tis_gae", 16, 1.5, "N")
    assert G.c1_resolution(M, {k1: {"state": "pass"}}, "lunar", False)["c1_status"] == "pass"
    r = G.c1_resolution(M, {k1: {"state": "fail"}}, "lunar", False)
    assert r["c1_status"] == "fallback_required" and r["fallback_required"] and r["c1_cap"] == 1.0
    r = G.c1_resolution(M, {k1: {"state": "fail"}, k15: {"state": "pass"}}, "lunar", True)
    assert (r["c1_status"], r["c1_cap"], r["c1_exploratory"]) == ("fallback_pass", 1.5, False)
    r = G.c1_resolution(M, {k1: {"state": "fail"}, k15: {"state": "fail"}}, "lunar", True)
    assert (r["c1_status"], r["c1_cap"], r["c1_exploratory"]) == ("fallback_fail", 1.5, True)


def test_u_statistic_by_hand():
    S = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    u = DR.u_split(S)
    # sum_{e != f} S_e . S_f = ||(2, 2)||^2 - (1 + 1 + 2) = 4, times E / (E - 1) = 3/2
    assert u["sys_sq"] == pytest.approx(6.0) and u["sys_signed"] == pytest.approx(math.sqrt(6.0))
    # deviations from the mean (2/3, 2/3): squared norms 5/9, 5/9, 2/9 -> 4/3, times 3/2
    assert u["noise_var"] == pytest.approx(2.0) and u["raw"] == pytest.approx(math.sqrt(8.0))
    neg = DR.u_split(torch.tensor([[1.0], [-1.0]], dtype=torch.float64))
    assert neg["sys_sq"] == pytest.approx(-4.0) and neg["sys_signed"] == pytest.approx(-2.0)  # (0 - 2) x 2/1
    T = torch.tensor([[2.0, 0.0], [0.0, 0.0], [1.0, 3.0]], dtype=torch.float64)
    # <sum S, sum T> = (2,2).(3,3) = 12; sum_e S_e.T_e = 2 + 0 + 4 = 6 -> 6 x 3/2
    assert DR.u_cross(S, T) == pytest.approx(9.0)


def _fake_diag(kind: str, seed: int = 0, E: int = 6):
    """A tiny synthetic diag dict (actor, states, behaviour data, advantages, episode rows) for episode_split."""
    from sc_rl.policies import CategoricalActor, TanhGaussianActor

    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    lens = rng.integers(2, 6, size=E)
    rows = np.repeat(np.arange(E), lens)
    N, obs = len(rows), 3
    X = torch.randn(N, obs, generator=g, dtype=torch.float64)
    if kind == "categorical":
        torch.manual_seed(seed)
        actor = CategoricalActor(obs, 4, [8]).double()
        logq = torch.log_softmax(torch.randn(N, 4, generator=g, dtype=torch.float64) * 2.0, -1).numpy()
        act = np.array([rng.choice(4, p=np.exp(l)) for l in logq])
        b = {"logq": logq, "action": act, "episode_row": rows}
    else:
        torch.manual_seed(seed)
        actor = TanhGaussianActor(obs, 2, [8], -0.5, (-5.0, 2.0), -np.ones(2), np.ones(2)).double()
        with torch.no_grad():
            actor.mean_net[-1].weight.mul_(100.0)                   # make p and q differ so truncation is active
        mu_q = rng.normal(size=(N, 2)) * 0.5
        ls_q = np.full((N, 2), -0.3)
        b = {"mu_q": mu_q, "log_std_q": ls_q, "latent": mu_q + np.exp(ls_q) * rng.normal(size=(N, 2)), "episode_row": rows}
    A = rng.normal(size=N) + 0.5 * np.repeat(rng.normal(size=E), lens)
    return {"actor": actor, "X": X, "batch": b, "A_used": A, "cap": 1.0}


def _design_check():
    spec = importlib.util.spec_from_file_location("design_cap_check", ROOT / "scripts" / "next_phase" / "design_cap_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("kind", ["categorical", "gaussian"])
def test_episode_split_matches_design_check_and_direct(kind):
    d = _fake_diag(kind)
    ours = DR.episode_split(d, None, K=64, seed=5)
    ref = _design_check().episode_split(d, 1.0, K=64, seed=5)                  # full-batch masking version
    for k in ("base_raw", "base_sys_sq", "base_noise_var", "corr_raw", "corr_sys_sq", "corr_noise_var", "sc_sys_sq",
              "sc_noise_var"):
        assert ours[k] == pytest.approx(ref[k], rel=1e-9, abs=1e-14), k
    if kind == "categorical":                                                  # direct: per-state m_w and w z
        from sc_rl.followup import diagnose as D

        actor, X, b, A = d["actor"], d["X"], d["batch"], torch.as_tensor(d["A_used"])
        m = D.per_state_centers(actor, X, b, 1.0)                              # [N, P] exact m_w(s_t)
        N, rows = X.shape[0], b["episode_row"]
        Sc = torch.stack([(A[rows == e, None] * m[torch.as_tensor(rows == e)]).sum(0) / N for e in np.unique(rows)])
        E = Sc.shape[0]
        tot = Sc.sum(0)
        by_hand = sum(float(Sc[i] @ Sc[j]) for i in range(E) for j in range(E) if i != j) * E / (E - 1)
        assert ours["corr_sys_sq"] == pytest.approx(by_hand, rel=1e-9)
        assert ours["corr_raw"] == pytest.approx(float(tot.norm()), rel=1e-9)
        assert ours["corr_sys_sq"] != pytest.approx(0.0)                        # the example has a real drift


def test_pooled_S_bootstrap_and_g2_rule(M):
    rows = []
    for s, (num, den) in {0: (2.0, 10.0), 1: (1.0, 5.0), 2: (3.0, 5.0)}.items():
        for half in (0.5, 0.5):
            rows.append({"seed": s, "corr_sys_sq": num * half, "base_raw": math.sqrt(den * half), "sc_noise_var": 1.0,
                         "base_noise_var": 2.0, "base_sys_sq": 0.0, "base_corr_sys_dot": 0.0, "episodes": 10,
                         "sys_cos_base_corr": 0.0})
    rows.append({"seed": 2, "skip": "not_full_age"})
    p = DR.pooled(rows, n_boot=10_000, lower_q=0.10, seed=0)
    assert p["S"] == pytest.approx(6.0 / 20.0) and p["n_checkpoints"] == 6 and p["skipped"] == {"not_full_age": 1}
    assert p["noise_var_ratio_sc_over_base"] == pytest.approx(0.5) and p["S_by_seed"]["2"] == pytest.approx(0.6)
    assert 0 < p["bootstrap"]["lower_bound"] <= p["S"]
    rows[0]["corr_sys_sq"] = -30.0                                             # one seed dominated by noise
    assert DR.pooled(rows, n_boot=10_000, seed=0)["bootstrap"]["lower_bound"] < 0
    key = lambda lv: P.pilot_key("lunar", "tis_gae", 16, 1.0, lv)  # noqa: E731
    c1 = {"c1_cap": 1.0, "c1_status": "pass"}
    g1 = {key(lv): {"state": "pass"} for lv in ("N", "D1", "D2")}
    S = {key("N"): {"state": "ok", "S": 0.02}, key("D1"): {"state": "ok", "S": 0.03, "bootstrap": {"lower_bound": 0.01}},
         key("D2"): {"state": "ok", "S": 0.05, "bootstrap": {"lower_bound": 0.01}}}
    out = G.g2_task(M, "lunar", c1, g1, S)                                     # D1 < 2 S(N): W = D2
    assert out["W"] == "D2" and out["W_passed"] and not out["candidates"]["D1"]["pass"]
    g1[key("D2")] = {"state": "fail"}
    out = G.g2_task(M, "lunar", c1, g1, S)
    assert (out["W"], out["W_passed"], out["W_status"]) == ("D1", False, "none_passed")
    S[key("N")]["S"] = -0.5                                                     # S(N) < 0: requirement is S >= 0
    assert G.g2_task(M, "lunar", c1, g1, S)["W"] == "D1" and G.g2_task(M, "lunar", c1, g1, S)["W_passed"]
    S[key("D1")]["bootstrap"]["lower_bound"] = -1e-9
    assert not G.g2_task(M, "lunar", c1, g1, S)["W_passed"]
    S[key("D1")]["state"] = "pending"
    assert G.g2_task(M, "lunar", c1, g1, S)["W_status"] == "pending"


# ----------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_sign_flip_mc_agrees_with_exact(seed):
    d = np.random.default_rng(seed).normal(0.4, 1.0, size=9)
    ex = ST.sign_flip_exact(d)
    mc = ST.sign_flip_mc(d)                                                     # 10^6 flips, seed 12345
    assert mc["flips"] == 1_000_000 and mc["seed"] == 12345
    assert abs(mc["p"] - ex) < 5 * mc["mc_se"] + 2e-6
    from sc_rl.analysis import sign_flip_pvalue

    assert ex == pytest.approx(sign_flip_pvalue(d))                            # the earlier phases' exact test
    pos = np.abs(d) + 0.1                                                      # all one sign: exact p = 2 / 2^n
    assert ST.sign_flip_exact(pos) == pytest.approx(2 / 2 ** 9)
    assert ST.sign_flip_mc(np.zeros(5))["p"] == 1.0
    assert ST.sign_flip_mc(pos, flips=1000, seed=0)["p"] >= 1 / 1001


def test_holm_and_paired_contrasts():
    adj = ST.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": float("nan")})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)
    assert math.isnan(adj["d"])
    on = {300: 5.0, 301: 7.0, 302: float("nan"), 303: 1.0}
    off = {300: 4.0, 301: 2.0, 302: 0.0, 304: 3.0}
    p = ST.paired(on, off)
    assert p["seeds"] == [300, 301] and p["d"] == {300: 1.0, 301: 5.0} and p["missing_or_failed"] == [302, 303, 304]
    assert p["n_a_failed"] == 1
    it = ST.interaction({300: 1.0, 301: 5.0, 305: 2.0}, {300: 0.5, 301: 1.0})
    assert it["d"] == {300: 0.5, 301: 4.0}
    s = ST.summarize([1.0, 2.0, 3.0, 4.0], delta=10.0, equiv=18.0, flips=10_000)
    assert s["mean"] == 2.5 and s["ci_inside_pm_equiv"] and s["y_mean_over_delta"] == 0.25
    w = ST.worst_rank_test({1: 5.0, 2: float("nan"), 3: 2.0}, {1: 1.0, 2: 3.0, 3: 0.0}, flips=1000)
    assert w["failed_a"] == 1 and w["n"] == 3
    ev = [{"tag": "interval", "learner": {"undisc_return": 100.0}}, {"tag": "final", "learner": {"undisc_return": 20.0}}]
    assert ST.unstable(ev, 0.0) is True and ST.unstable(ev, -100.0) is False


# ----------------------------------------------------------------------------
# freeze / verify round trip (synthetic gates; nothing runs)
# ----------------------------------------------------------------------------


def frozen_inputs_root(tmp_path, M, res, matrix_edit=None):
    """A scratch NP root with synthetic complete gates and fake (manifest-only) pilots, ready to freeze.

    matrix_edit(dict) may change the copied matrix before anything is hashed (e.g. fewer sign flips)."""
    import yaml

    from sc_rl.followup.config import followup_code_hash
    from sc_rl.utils import sha256_file

    cfg_root = tmp_path / "configs"
    shutil.copytree(P.CONFIGS, cfg_root, ignore=shutil.ignore_patterns("gates.json", "preregistration*",
                                                                       "run_manifest*", "frozen_inputs"))
    roots = P.Roots(cfg_root, tmp_path / "results")
    if matrix_edit is not None:
        m = yaml.safe_load(roots.matrix.read_text())
        matrix_edit(m)
        roots.matrix.write_text(yaml.safe_dump(m, sort_keys=False))
    M = P.load_np_matrix(roots.matrix)
    write_json(roots.resolutions, res)
    states = {}
    for r in P.pilot_plan(M, res):                                             # fake complete pilots
        d = roots.results / "runs" / r.spec.run_id
        write_json(d / "manifest.json", {"code_hash": followup_code_hash(), "config_hash": r.config_hash,
                                         "run": r.spec.to_dict(), "config": {"nominal_steps": r.nominal}})
        write_json(d / "status.json", {"state": "complete"})
        states[r.spec.run_id] = "complete"
    rows_file = roots.results / "pilot" / "gate_checkpoints.json"
    write_json(rows_file, {"G2_split_rows": [], "G3_k_rows": []})
    gates = {"complete": True, "pending": [], "matrix_sha256": sha256_file(roots.matrix),
             "design_sha256": sha256_file(roots.design), "resolutions_sha256": sha256_file(roots.resolutions),
             "pilot_code_hashes": {k: followup_code_hash() for k in states}, "pilot_states": states,
             "checkpoint_rows_file": str(rows_file), "checkpoint_rows_sha256": sha256_file(rows_file),
             "resolved": synthetic_resolved(M), "G1": {"tasks": {}}, "G2": {"tasks": {}}, "G3": {"rows": {}},
             "fallback_tasks_run": []}
    write_json(roots.gates, gates)
    return roots, M


def test_freeze_verify_roundtrip(tmp_path, M, res):
    from sc_rl.followup.config import followup_code_hash
    from sc_rl.followup.runner import frozen_problem
    from sc_rl.next_phase import freeze as F
    from sc_rl.utils import sha256_file

    roots, M = frozen_inputs_root(tmp_path, M, res)
    cfg_root = roots.configs
    logs = []
    assert F.freeze(M, roots, res, log=logs.append) == 0, logs
    assert F.verify(roots) == []
    pre, man = read_json(roots.prereg), read_json(roots.manifest)
    assert pre["code_hash"] == followup_code_hash() and man["n_runs"] == 2180
    assert pre["user_authorisation"]["date"] == "2026-11-06" and "no limitation on resources" in pre["user_authorisation"]["verbatim"]
    assert set(pre["files"]) == {"DESIGN.md", "experiment_matrix.yaml", "gates.json", "pilot_resolutions.json"}
    assert pre["families"]["F1"]["holm_size"] == 2
    arms = [(x["a"]["arm"], x["b"]["arm"]) for x in pre["families"]["practical"]]   # YAML on/off -> strings
    assert len(arms) == 8 and set(arms) == {("on", "off"), ("off", "off")}
    assert P.arm_name(True) == "on" and P.arm_name("off") == "off"
    with pytest.raises(ValueError):
        P.arm_name("yes")
    assert set(pre["analysis_code"]) == set(F.ANALYSIS_CODE) and F.analysis_code_changes(pre) == []
    for n, f in F.frozen_inputs(roots).items():                                # byte copies of the frozen inputs
        assert sha256_file(cfg_root / "frozen_inputs" / n) == pre["files"][n]["sha256"]
    runs = F.frozen_runs(roots)
    assert [r.spec.run_id for r in runs] == [r["run_id"] for r in man["runs"]] and runs[0].worst_eval > 0
    assert frozen_problem(runs[5].spec, M, res, {"frozen_manifest": "run_manifest.json"}, cfg_root) is None
    assert F.freeze(M, roots, res, log=logs.append) == 2                       # refuses to refreeze
    assert F.freeze(M, roots, res, force=True, log=logs.append) == 0           # allowed: nothing started
    d = roots.results / "runs" / runs[0].spec.run_id
    write_json(d / "status.json", {"state": "running"})
    assert F.freeze(M, roots, res, force=True, log=logs.append) == 2           # never once a run started
    frozen_gates = roots.gates.read_bytes()
    g = read_json(roots.gates)
    g["resolved"]["tasks"]["lunar"]["W"] = "D2"
    write_json(roots.gates, g)
    errs = F.verify(roots)
    assert any("gates.json changed" in e and "frozen_inputs" in e for e in errs)   # and says where the bytes are
    shutil.copyfile(cfg_root / "frozen_inputs" / "gates.json", roots.gates)    # restorable
    assert roots.gates.read_bytes() == frozen_gates and F.verify(roots) == []
    bad = copy.deepcopy(runs[1].spec)
    bad.overrides = {**bad.overrides, "critic_lr": 5e-4}
    assert frozen_problem(bad, M, res, {"frozen_manifest": "run_manifest.json"}, cfg_root) is not None
    json.dumps(pre)                                                            # serialisable


def test_freeze_refuses_when_the_gated_recipe_changed(tmp_path, M, res):
    """Review finding: a recipe change after the gates (pilot_resolutions.json, a pilot's config, its state) must
    stop the freeze, since the gates would then not describe the configuration Stage 1 runs."""
    from sc_rl.next_phase import freeze as F

    roots, M = frozen_inputs_root(tmp_path, M, res)
    gates = read_json(roots.gates)
    assert F.freeze_problems(M, roots, gates, res) == []
    res2 = copy.deepcopy(res)
    res2["actor_lr"]["lunar"]["tis_gae"] = 3e-4                                # the reviewer's reproduction
    write_json(roots.resolutions, res2)
    errs = F.freeze_problems(M, roots, gates, res2)
    assert any("pilot_resolutions.json changed" in e for e in errs)
    assert any("ran a config other than the current plan" in e and ".lunar.tis_gae." in e for e in errs)
    logs = []
    assert F.freeze(M, roots, res2, log=logs.append) == 2 and not roots.prereg.exists()
    write_json(roots.resolutions, res)                                         # restored: only pilot edits now
    rid = next(iter(gates["pilot_states"]))
    write_json(roots.results / "runs" / rid / "status.json", {"state": "error"})
    assert any(f"pilot {rid} is error now" in e for e in F.freeze_problems(M, roots, gates, res))
    write_json(roots.results / "runs" / rid / "status.json", {"state": "complete"})
    g2 = copy.deepcopy(gates)
    g2["pilot_states"].pop(rid)
    assert any("not the pilot set the gates read" in e for e in F.freeze_problems(M, roots, g2, res))
    g3 = copy.deepcopy(gates)
    g3.pop("resolutions_sha256")                                               # gates.json from before the check
    assert any("pilot_resolutions.json changed" in e for e in F.freeze_problems(M, roots, g3, res))


def _run_next():
    spec = importlib.util.spec_from_file_location("np_run_next", ROOT / "scripts" / "next_phase" / "run_next.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gates_and_pilots_refused_after_freeze(tmp_path, M, res):
    """Review finding: `gates` after the freeze rewrote the frozen gates.json (and the checkpoint rows), which
    blocked confirm for good.  Now it refuses; --out DIR recomputes into DIR and leaves the frozen files alone."""
    from sc_rl.next_phase import freeze as F

    roots, M = frozen_inputs_root(tmp_path, M, res)
    assert F.freeze(M, roots, res, log=lambda *_: None) == 0
    RN = _run_next()
    common = ["--configs-root", str(roots.configs), "--results-root", str(roots.results), "--workers", "1"]
    rows = roots.results / "pilot" / "gate_checkpoints.json"
    before = (roots.gates.read_bytes(), rows.read_bytes())
    assert RN.main(["gates", *common]) == 2
    assert RN.main(["pilot", *common]) == 2 and RN.main(["pilot", "--dry-run", *common]) == 2
    assert RN.main(["gates", "--out", str(roots.configs), *common]) == 2       # --out onto the frozen files
    out = tmp_path / "recomputed"
    assert RN.main(["gates", "--out", str(out), *common]) == 0
    assert (roots.gates.read_bytes(), rows.read_bytes()) == before and F.verify(roots) == []
    g = read_json(out / "gates.json")
    assert g["checkpoint_rows_file"] == str(out / "gate_checkpoints.json") and (out / "gate_checkpoints.json").exists()
