"""FrozenLake-v1 exact-DP mechanism oracle: fast acceptance checks (FOLLOWUP_PROPOSAL.md 3.1, 4, 7.1).

Exact float64 identities on the real gymnasium table plus small, fixed-seed Monte Carlo runs on the real
environment (deterministic given the seeds).  Mechanism checks only, no training.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from sc_rl.followup import frozenlake as fl
from sc_rl.oracles_mdp import (autograd_policy_gradient, center, finite_difference_gradient,
                               literal_expected_gradient, make_estimator, make_pair, targets)

ROOT_SEED = 20261029


@pytest.fixture(scope="module")
def lake():
    return fl.build_frozenlake_mdp()


@pytest.fixture(scope="module")
def learners(lake):
    mdp, _ = lake
    l0 = fl.init_logits(ROOT_SEED, 1, 0.1)
    lm, info = fl.mid_logits(mdp, l0, fl.gate_threshold(mdp))
    return {"init": l0, "mid": lm, "D": fl.behavior_direction(ROOT_SEED, 1), "mid_info": info}


@pytest.fixture(scope="module")
def pairs(lake, learners):
    mdp, _ = lake
    D = learners["D"]
    return {fam: fl.frozenlake_pair(mdp, learners[fam], fl.softmax(learners[fam] + 1.0 * D)) for fam in ("init", "mid")}


def _scale(pair):
    return max(1.0, float(np.linalg.norm(targets(pair)["g_star"])))


def test_real_table_construction_and_terminal_absorption(lake):
    import gymnasium as gym

    mdp, info = lake
    assert (mdp.H, mdp.S, mdp.A, mdp.gamma) == (100, 16, 4, 1.0)
    assert info["max_episode_steps"] == mdp.H
    assert info["goal"] == 15 and info["holes"] == [5, 7, 11, 12]
    term = info["terminal_mask"]
    assert term.tolist() == [c in "HG" for c in "".join(info["desc"])]
    # independent read of the real table
    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True)
    P = env.unwrapped.P
    for s in range(16):
        for a in range(4):
            p_ref, r_ref = np.zeros(16), 0.0
            for prob, s2, r, _ in P[s][a]:
                p_ref[s2] += prob
                r_ref += prob * r
            assert np.allclose(mdp.P[:, s, a], p_ref, atol=0, rtol=0) or np.abs(mdp.P[:, s, a] - p_ref).max() < 1e-15
            assert np.all(mdp.R[:, s, a] == r_ref)
    for s in np.flatnonzero(term):  # absorbing, reward 0
        assert np.all(mdp.P[:, s, :, s] == 1.0) and np.all(mdp.R[:, s] == 0.0)
    assert np.isclose(mdp.R[0, 14, 1], 1 / 3) and mdp.R[0, 14, 0] == 0.0 and mdp.R[0, 0].max() == 0.0
    # a doctored table must be rejected, not patched
    bad = copy.deepcopy(P)
    bad[5][0] = [(1.0, 5, 1.0, True)]
    with pytest.raises(ValueError):
        fl.table_from_gym(bad, env.unwrapped.desc, 16, 4)
    bad = copy.deepcopy(P)
    bad[7][2] = [(1.0, 6, 0.0, True)]
    with pytest.raises(ValueError):
        fl.table_from_gym(bad, env.unwrapped.desc, 16, 4)
    env.close()
    J0, Js, gate = fl.uniform_success(mdp), fl.optimal_success(mdp), fl.gate_threshold(mdp)
    assert 0 < J0 < gate < Js <= 1
    assert abs(J0 - fl.exact_values(mdp, np.full((16, 4), 0.25))["J"]) < 1e-14
    x = np.random.default_rng(0).standard_normal((3, 16, 4))
    assert np.allclose(fl.success_probability(mdp, x), [fl.success_probability(mdp, xi) for xi in x], atol=1e-15)


def test_autograd_matches_finite_differences_all_coords(lake, learners):
    import torch

    mdp, _ = lake
    policy = fl.tabular_policy(mdp)
    th = torch.as_tensor(learners["mid"].ravel(), dtype=torch.float64)
    ag = autograd_policy_gradient(mdp, policy, th)
    fd = finite_difference_gradient(mdp, policy, th, None, 1e-6)
    assert fd.size == 64 and np.abs(fd - ag).max() < 1e-6
    assert np.abs(ag).max() > 1e-3  # not a vacuous zero gradient


def test_dp_matches_real_env_monte_carlo(lake):
    mdp, info = lake
    probs = np.full((16, 4), 0.25)
    ps = fl.PoolStats(mdp, probs)
    sampler = fl.FrozenLakeSampler(info)
    seeds = np.random.SeedSequence([ROOT_SEED, 11]).generate_state(3000, np.uint64)
    for b in range(0, 3000, 500):
        ps.add_batch(sampler.sample(probs, [ROOT_SEED, 12, b], seeds[b:b + 500]))
    sampler.close()
    r = ps.results(min_expected=50, min_count=300)
    assert r["episodes"] == 3000 and sampler.transitions == r["transitions"]
    assert abs(r["success_z"]) < 5
    assert r["occupancy_max_abs_z"] < 5.5 and r["occupancy_deterministic_cell_mismatches"] == 0
    assert r["value_max_abs_z"] < 5.5
    assert abs(r["mean_length_mc"] - r["expected_length_dp"]) < 0.5


def test_state_exact_baseline_makes_sc_a_noop_in_expectation(pairs):
    for pair in pairs.values():
        sc = _scale(pair)
        bs = fl.baseline_table(pair, "state_exact")
        b0 = fl.baseline_table(pair, "zero")
        for u, s in (("pg", "sc"), ("tis", "tis_sc")):
            Eu = fl.expected_update(pair, u, bs)
            for b in (bs, b0, fl.baseline_table(pair, "init_exact")):
                lit = literal_expected_gradient(pair, make_estimator(s), b)  # baseline actually used, literal centre
                assert np.abs(Eu - lit).max() <= 1e-12 * sc
            # with only the initial-state value the drift is not zero (the check above is not vacuous)
            bi = fl.baseline_table(pair, "init_exact")
            drift = fl.expected_update(pair, u, bi) - fl.expected_update(pair, s, bi)
            assert np.linalg.norm(drift) > 1e-6 * sc


def test_exact_is_center_zero_and_is_equals_is_sc(lake, pairs, learners):
    mdp, _ = lake
    for pair in pairs.values():
        sc = _scale(pair)
        assert pair.full_action_support
        assert np.abs(center(pair, "is")[pair.dq > 0]).max() <= 1e-12
        tg = targets(pair)
        for b in fl.BASELINES:
            bt = fl.baseline_table(pair, b)
            E_is = fl.expected_update(pair, "is", bt)
            assert np.abs(E_is - fl.expected_update(pair, "is_sc", bt)).max() == 0.0  # identity used
            assert np.abs(E_is - literal_expected_gradient(pair, make_estimator("is_sc"), bt)).max() <= 1e-12 * sc
            assert np.abs(E_is - tg["g_dq_Qq"]).max() <= 1e-12 * sc
        assert np.linalg.norm(tg["g_dq_Qq"] - tg["g_star"]) > 1e-3 * np.linalg.norm(tg["g_star"])  # mismatch remains
    # support gap: the centre is no longer zero and exact IS misses the full-support target; no epsilon patch
    qg, sel = fl.support_gap_behavior(pairs["mid"], 4)
    gp = fl.frozenlake_pair(mdp, learners["mid"], qg)
    assert not gp.full_action_support and len(sel) == 4
    assert np.linalg.norm(center(gp, "is"), axis=-1).max() > 1e-3
    T = targets(gp)["g_dq_Qq"]
    for e in ("is", "is_sc"):
        g = fl.expected_update(gp, e, fl.baseline_table(gp, "state_exact"))
        assert np.linalg.norm(g - T) > 1e-3 * np.linalg.norm(T)


def test_vtrace_fixed_point_and_nonzero_conditional_advantage(lake, pairs):
    mdp, _ = lake
    for pair in pairs.values():
        pi_rho = fl.pi_rho_policy(pair, 1.0)
        ev = fl.exact_values(mdp, pi_rho)
        vx = fl.vtrace_expectation(pair, ev["V"])
        live = pair.dq > 0
        assert np.abs(vx["D"][live]).max() <= 1e-12          # V = V^{pi_rho} is the V-trace fixed point
        ident = ((pair.q - pi_rho) * ev["Q"]).sum(-1)
        assert np.abs(vx["Aq"] - ident)[live].max() <= 1e-12
        assert np.abs(vx["Aq"][live]).max() > 1e-4          # yet E_q[A_VT | s, t] != 0: drift factor is not Vq - V
        assert vx["drift_identity_err"] <= 1e-12
        vq = fl.vtrace_expectation(pair, pair.Vq)            # V^q is not the V-trace fixed point
        assert np.abs(vq["D"][live]).max() > 1e-6


def test_production_loss_expectation_matches_dp(lake, pairs):
    mdp, info = lake
    pair = pairs["init"]
    pm = fl.PairMC(pair, 2.0, 8, [2, 8], production=True, vtrace=True, autograd_vtrace_batches=3)
    sampler = fl.FrozenLakeSampler(info)
    nb = 150
    seeds = np.random.SeedSequence([ROOT_SEED, 21]).generate_state(64 * nb, np.uint64)
    for b in range(nb):
        pm.add_batch(sampler.sample(pair.q[0], [ROOT_SEED, 22, b], seeds[64 * b:64 * (b + 1)]))
    sampler.close()
    assert sampler.transitions < 120_000
    r = pm.results(z_max=5.0)
    assert r["numpy_vs_production_autograd_max_abs"] <= 1e-10
    assert r["vtrace_numpy_vs_autograd_max_abs"] <= 1e-10
    assert r["production_is_center_grad_max_abs_per_step"] <= 1e-14
    for key in ("production|tis|group_loo", "production|tis_sc|group_loo", "production|tis|state_exact",
                "production|tis_sc|state_exact", "loo_diff|n2-n8|tis", "loo_drift|n8|tis",
                "vtrace|V_q|native", "vtrace|V_q|sc", "vtrace|V_pirho|sc", "vtrace|V_pirho|D0"):
        t = r["tests"][key]
        assert t["pass"], (key, t)


def test_mask_removes_post_termination_updates(lake, learners):
    import torch

    mdp, info = lake
    term = info["terminal_mask"]
    lg = learners["init"]
    q = fl.softmax(lg + learners["D"])
    raw = make_pair(mdp, fl.tabular_policy(mdp), torch.as_tensor(lg.ravel()), q)
    pair = fl.mask_pair(raw)
    assert np.all(pair.dq[:, term] == 0) and np.all(pair.dp[:, term] == 0)
    assert raw.dq[:, term].sum() > 1.0  # the unmasked DP keeps ended episodes on the terminals
    assert fl.g_star_mask_error(raw, pair) <= 1e-15
    bi = fl.baseline_table(pair, "init_exact")
    coords = np.flatnonzero(np.repeat(term, 4))  # tabular logits of terminal states
    for e in fl.ESTIMATORS:
        g = fl.expected_update(pair, e, bi)
        assert np.all(g[coords] == 0.0), e
    phantom = fl.expected_update(raw, "pg", fl.baseline_table(raw, "init_exact"))
    assert np.abs(phantom[coords]).max() > 1e-6  # what the mask prevents


def test_group_loo_baseline_helper():
    G = np.array([1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    assert np.allclose(fl.group_loo_baseline(G, 3), [0.0, 0.5, 0.5, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        fl.group_loo_baseline(G, 4)
    V = np.arange(12.0).reshape(3, 4)
    st = np.array([[1, 2, 0], [3, 0, 0]])
    va = np.array([[True, True, False], [True, False, False]])
    assert np.array_equal(fl.oracle_state_baseline(V, st, va), [[1.0, 6.0, 0.0], [3.0, 0.0, 0.0]])
