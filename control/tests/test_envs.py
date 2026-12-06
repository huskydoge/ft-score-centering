"""Environment acceptance tests: QueueSwitch (PROPOSAL.md 5.2), Reacher / Pendulum wrappers (5.3),
symbolic MiniGrid (5.4)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sc_rl.envs import make_batch_env
from sc_rl.envs.queue_switch import (HEURISTICS, IDLE, QueueSwitchSpec, QueueSwitchVec, heuristic_hysteresis,
                                     heuristic_random, heuristic_round_robin)
from sc_rl.harness import build_actor
from sc_rl.policies import n_params
from sc_rl.rollouts import BehaviorPolicy, Snapshot, collect_episodes

# ----------------------------------------------------------------------------
# QueueSwitch: independent reference implementation of the PROPOSAL 5.2 rules
# ----------------------------------------------------------------------------


def ref_step(q, server, t, a, u_t, hot0, s: QueueSwitchSpec):
    """One step written directly from the spec: service/switch, then Bernoulli arrivals, then overflow."""
    nq = s.n_queues
    q = list(q)
    served = switched = 0
    if a < nq:
        if a == server:
            if q[a] > 0:
                q[a] -= 1
                served = 1
        else:  # switching consumes this step's service opportunity
            server, switched = a, 1
    hot = (hot0 + t // s.hot_period) % nq
    arrivals = [int(u_t[j] < (s.hot_prob if j == hot else s.cold_prob)) for j in range(nq)]
    newq = [x + y for x, y in zip(q, arrivals)]
    dropped = sum(max(x - s.capacity, 0) for x in newq)
    q = [min(x, s.capacity) for x in newq]
    r = -(s.queue_cost * sum(q) + s.drop_cost * dropped + s.switch_cost * switched)
    return q, server, r, dropped, switched, served, arrivals


def ref_round_robin(q, pos):
    if q[pos] > 0:
        return pos
    nq = len(q)
    for k in range(1, nq):
        if q[(pos + k) % nq] > 0:
            return (pos + k) % nq
    return IDLE


def ref_hysteresis(q, pos, margin=2):
    if max(q) == 0:
        return IDLE
    longest = min(j for j in range(len(q)) if q[j] == max(q))
    if q[pos] > 0 and q[longest] <= q[pos] + margin:
        return pos
    return longest


def set_state(env: QueueSwitchVec, q, server):
    env.q[:] = np.asarray(q, dtype=np.int64)
    env.server[:] = np.asarray(server, dtype=np.int64)


def test_queue_switch_matches_reference_dynamics_and_reward():
    s = QueueSwitchSpec()
    n = 6
    env = QueueSwitchVec(n, s)
    seeds = [11, 12, 13, 14, 15, 16]
    env.reset(seeds)
    assert env._u.shape == (n, s.horizon, s.n_queues)  # exactly four arrival uniforms per step, pre-drawn
    U, hot0 = env._u.copy(), env.hot0.copy()
    q = [[0] * s.n_queues for _ in range(n)]
    server = env.server.copy().tolist()
    assert np.all(env.q == 0)
    rng = np.random.default_rng(0)
    totals = {"dropped": 0, "switched": 0, "served": 0}
    for t in range(s.horizon):
        a = rng.integers(0, s.n_actions, size=n)
        _, r, term, trunc, info = env.step(a)
        for i in range(n):
            q[i], server[i], ri, dr, sw, sv, _ = ref_step(q[i], server[i], t, int(a[i]), U[i, t], int(hot0[i]), s)
            assert r[i] == pytest.approx(ri, abs=1e-12)
            assert (info["dropped"][i], info["switched"][i], info["served"][i]) == (dr, sw, sv)
            totals["dropped"] += dr
            totals["switched"] += sw
            totals["served"] += sv
        assert np.array_equal(env.q, np.array(q)) and np.array_equal(env.server, np.array(server))
        assert not term.any()
        assert bool(trunc.all()) == (t == s.horizon - 1)
    assert not env.active.any()
    assert all(v > 0 for v in totals.values())  # overflow, switching and service were all exercised
    with pytest.raises(AssertionError):
        env.step(np.zeros(n, dtype=np.int64))  # no steps past the fixed horizon


def test_queue_switch_seeded_reset_is_deterministic_and_observable():
    s = QueueSwitchSpec()
    a, b = QueueSwitchVec(4, s), QueueSwitchVec(4, s)
    oa, ob = a.reset([1, 2, 3, 4]), b.reset([1, 2, 3, 4])
    assert np.array_equal(oa, ob) and np.array_equal(a._u, b._u)
    many = QueueSwitchVec(64, s)
    many.reset(list(range(64)))
    assert len(set(many.hot0.tolist())) == s.n_queues and len(set(many.server.tolist())) == s.n_queues
    o = many.obs()
    assert np.array_equal(o[:, s.n_queues:2 * s.n_queues].argmax(1), many.server)  # observable start state
    assert np.array_equal(o[:, 2 * s.n_queues:3 * s.n_queues].argmax(1), many.hot0)


def test_queue_switch_arrival_stream_independent_of_actions():
    s = QueueSwitchSpec(capacity=10_000)  # no overflow: per-queue arrivals are recoverable from the state
    seeds = [7, 8, 9]

    def arrivals_under(policy):
        env = QueueSwitchVec(len(seeds), s)
        env.reset(seeds)
        out = []
        for _ in range(s.horizon):
            a = policy(env)
            q_before, pos = env.q.copy(), env.server.copy()
            _, _, _, _, info = env.step(a)
            after_service = q_before.copy()
            after_service[np.arange(len(seeds)), pos] -= info["served"]
            out.append(env.q - after_service)
        return np.stack(out, 1), env

    rng = np.random.default_rng(3)
    arr_rand, env = arrivals_under(lambda e: heuristic_random(e, rng))
    arr_hyst, _ = arrivals_under(heuristic_hysteresis)
    arr_idle, _ = arrivals_under(lambda e: np.full(e.n, IDLE))
    assert np.array_equal(arr_rand, arr_hyst) and np.array_equal(arr_rand, arr_idle)
    # and they are the Bernoulli draws u < p(hot_t) of the pre-drawn uniforms
    t = np.arange(s.horizon)
    hot = (env.hot0[:, None] + t[None] // s.hot_period) % s.n_queues
    probs = np.where(np.arange(s.n_queues)[None, None] == hot[..., None], s.hot_prob, s.cold_prob)
    assert np.array_equal(arr_rand, (env._u < probs).astype(np.int64))


def test_queue_switch_service_switch_idle_and_capacity_rules():
    s = QueueSwitchSpec(hot_prob=0.0, cold_prob=0.0)  # no arrivals: isolate the action semantics
    env = QueueSwitchVec(4, s)
    env.reset([0, 1, 2, 3])
    set_state(env, [[3, 2, 0, 0], [3, 2, 0, 0], [0, 2, 0, 0], [3, 2, 0, 0]], [0, 0, 0, 0])
    _, r, _, _, info = env.step(np.array([0, 1, 0, IDLE]))
    # 0: serve current non-empty queue; 1: switch -> no service; 2: serve empty current queue -> nothing; 3: idle
    assert env.q.tolist() == [[2, 2, 0, 0], [3, 2, 0, 0], [0, 2, 0, 0], [3, 2, 0, 0]]
    assert env.server.tolist() == [0, 1, 0, 0]
    assert info["served"].tolist() == [1, 0, 0, 0] and info["switched"].tolist() == [0, 1, 0, 0]
    expect = -(s.queue_cost * env.q.sum(1) + s.switch_cost * info["switched"])
    assert np.allclose(r, expect, atol=1e-12, rtol=0)
    # capacity: arrivals beyond 32 are dropped and charged drop_cost each
    s2 = QueueSwitchSpec(hot_prob=1.0, cold_prob=1.0)
    env2 = QueueSwitchVec(1, s2)
    env2.reset([5])
    set_state(env2, [[32, 32, 31, 0]], [3])
    _, r2, _, _, info2 = env2.step(np.array([IDLE]))
    assert env2.q.tolist() == [[32, 32, 32, 1]] and info2["dropped"].tolist() == [2]
    assert r2[0] == pytest.approx(-(s2.queue_cost * 97 + s2.drop_cost * 2), abs=1e-12)
    with pytest.raises(ValueError):
        env2.step(np.array([s2.n_actions]))


def test_queue_switch_idle_policy_conserves_jobs():
    s = QueueSwitchSpec()
    env = QueueSwitchVec(5, s)
    env.reset([21, 22, 23, 24, 25])
    dropped = np.zeros(5, dtype=np.int64)
    for _ in range(s.horizon):
        _, _, _, _, info = env.step(np.full(5, IDLE))
        dropped += info["dropped"]
    t = np.arange(s.horizon)
    hot = (env.hot0[:, None] + t[None] // s.hot_period) % s.n_queues
    probs = np.where(np.arange(s.n_queues)[None, None] == hot[..., None], s.hot_prob, s.cold_prob)
    arrived = (env._u < probs).sum((1, 2))
    assert np.array_equal(arrived, env.q.sum(1) + dropped)  # nothing served: every job is queued or dropped
    assert dropped.sum() > 0


def test_queue_switch_observation_features():
    s = QueueSwitchSpec()
    env = QueueSwitchVec(3, s)
    o = env.reset([4, 5, 6])
    assert o.shape == (3, 14) and o.dtype == np.float32 and env.obs_dim == 14
    rng = np.random.default_rng(1)
    for t in range(s.horizon):
        o = env.obs()
        hot = (env.hot0 + t // s.hot_period) % s.n_queues
        assert np.allclose(o[:, :4], env.q / s.capacity)
        assert np.array_equal(o[:, 4:8], np.eye(4)[env.server]) and np.array_equal(o[:, 8:12], np.eye(4)[hot])
        assert np.allclose(o[:, 12], (s.hot_period - t % s.hot_period) / s.hot_period)
        assert np.allclose(o[:, 13], (s.horizon - t) / s.horizon)
        raw = env.raw_obs()
        assert np.array_equal(raw[:, :4], env.q) and np.array_equal(raw[:, 4], env.server)
        assert np.array_equal(raw[:, 5], hot) and np.all(raw[:, 6] == t)
        env.step(rng.integers(0, s.n_actions, size=3))
    assert np.array_equal(env.hot(), (env.hot0 + s.horizon // s.hot_period) % s.n_queues)


def test_queue_switch_heuristics_follow_spec_exactly():
    env = QueueSwitchVec(1, QueueSwitchSpec())
    env.reset([0])
    cases = {  # (q, server) -> (round_robin, hysteresis)
        ((3, 1, 0, 0), 1): (1, 1),      # stay: longest 3 <= 1 + 2
        ((4, 1, 0, 0), 1): (1, 0),      # hysteresis switches: 4 > 1 + 2
        ((4, 1, 4, 0), 3): (0, 0),      # current empty; RR cycles 3->0; tie 0/2 -> smallest index
        ((5, 0, 5, 0), 2): (2, 2),      # tie with current queue: keep
        ((5, 0, 0, 0), 2): (0, 0),      # RR wraps around 3 -> 0
        ((0, 0, 0, 3), 2): (3, 3),
        ((0, 0, 0, 0), 1): (IDLE, IDLE),  # all empty -> idle
    }
    for (q, pos), (rr, hy) in cases.items():
        set_state(env, [q], [pos])
        assert heuristic_round_robin(env)[0] == rr, (q, pos)
        assert heuristic_hysteresis(env)[0] == hy, (q, pos)
    rng = np.random.default_rng(2)
    many = QueueSwitchVec(500, QueueSwitchSpec())
    many.reset(list(range(500)))
    set_state(many, rng.integers(0, 5, size=(500, 4)) * (rng.random((500, 4)) < 0.6), rng.integers(0, 4, size=500))
    rr, hy = heuristic_round_robin(many), heuristic_hysteresis(many)
    for i in range(500):
        assert rr[i] == ref_round_robin(many.q[i].tolist(), int(many.server[i]))
        assert hy[i] == ref_hysteresis(many.q[i].tolist(), int(many.server[i]))
    assert set(HEURISTICS) == {"round_robin", "hysteresis"}


def test_queue_switch_heuristics_beat_random(base_plan):
    gate = base_plan["pilot"]["learning_gate"]["queue_switch"]
    n, gamma = int(gate["gate_episodes"]), float(base_plan["tasks"]["queue_switch"]["gamma"])
    seeds = [int(base_plan["seeds"]["gate_env_seed_base"]) + i for i in range(n)]

    def disc_return(policy):
        env = QueueSwitchVec(n, QueueSwitchSpec(**base_plan["tasks"]["queue_switch"]["env_kwargs"]))
        env.reset(seeds)
        G = np.zeros(n)
        for t in range(env.horizon):
            _, r, *_ = env.step(policy(env))
            G += gamma**t * r
        return G.mean()

    rng = np.random.default_rng(0)
    j_rand = disc_return(lambda e: heuristic_random(e, rng))
    for name, h in HEURISTICS.items():
        j_h = disc_return(h)
        assert j_h - j_rand >= float(gate["heuristic_vs_random_frac"]) * abs(j_rand), name
        assert j_h - j_rand >= 0.5 * abs(j_rand), name  # a large margin, not a marginal pass


def test_queue_switch_actor_size(base_plan):
    task = base_plan["tasks"]["queue_switch"]
    env = make_batch_env(task, 2)
    actor = build_actor(task, env, 0)
    h = task["hidden"]
    expect = (14 * h[0] + h[0]) + (h[0] * h[1] + h[1]) + (h[1] * 5 + 5)
    assert n_params(actor) == expect and 5000 < expect < 6000  # "about 5.4k"


# ----------------------------------------------------------------------------
# Reacher / Pendulum wrappers
# ----------------------------------------------------------------------------


def gaussian_behavior(task, env, seed=0):
    actor = build_actor(task, env, seed)
    return actor, BehaviorPolicy(actor, Snapshot(0, {k: v.clone() for k, v in actor.state_dict().items()}, "h0"))


def test_reacher_wrapper_obs_horizon_and_objective_terminal(base_plan):
    task = base_plan["tasks"]["reacher"]
    env = make_batch_env(task, 3)
    assert env.raw_obs_dim == 10 and env.obs_dim == 11 and env.horizon == 50 and env.act_dim == 2
    assert np.array_equal(env.action_low, [-1, -1]) and np.array_equal(env.action_high, [1, 1])
    actor, beh = gaussian_behavior(task, env)
    assert torch.equal(actor.action_scale, torch.ones(2)) and torch.equal(actor.action_bias, torch.zeros(2))
    b = collect_episodes(env, beh, [1, 2, 3], np.random.default_rng(0), [0, 1, 2])
    H = 50
    assert b.obs.shape == (3, H, 11) and np.all(b.length == H) and b.valid.all()
    assert np.all(b.objective_terminal[:, H - 1]) and b.objective_terminal.sum() == 3
    assert np.all(b.truncated[:, H - 1]) and not b.truncated[:, :H - 1].any() and not b.terminated.any()
    assert np.allclose(b.obs[:, :, -1], (H - np.arange(H)) / H)
    assert np.allclose(b.next_obs[:, H - 1, -1], 0.0)
    assert np.allclose(b.obs[:, :, :10], b.raw_obs.astype(np.float32))
    assert np.allclose(b.action, np.tanh(b.latent), atol=1e-12)


def test_pendulum_action_scale_two(base_plan):
    task = dict(base_plan["tasks"]["reacher"], env_id=base_plan["tasks"]["reacher"]["smoke_env_id"], horizon=40)
    env = make_batch_env(task, 4)
    assert np.array_equal(env.action_low, [-2.0]) and np.array_equal(env.action_high, [2.0]) and env.obs_dim == 4
    actor, beh = gaussian_behavior(task, env, seed=1)
    assert torch.equal(actor.action_scale, torch.tensor([2.0])) and torch.equal(actor.action_bias, torch.zeros(1))
    with torch.no_grad():
        actor.log_std.fill_(1.0)  # wide latent -> many saturated actions
    beh = BehaviorPolicy(actor, Snapshot(0, {k: v.clone() for k, v in actor.state_dict().items()}, "h"))
    b = collect_episodes(env, beh, [0, 1, 2, 3], np.random.default_rng(0), [0, 1, 2, 3])
    assert np.allclose(b.action, 2.0 * np.tanh(b.latent), atol=1e-12)
    assert np.abs(b.action).max() <= 2.0 and np.abs(b.action).max() > 1.5
    assert np.all(b.length == 40) and np.all(b.objective_terminal[:, 39])


# ----------------------------------------------------------------------------
# symbolic MiniGrid (optional transfer task)
# ----------------------------------------------------------------------------


def test_minigrid_symbolic_obs_and_early_termination():
    from sc_rl.envs.minigrid_symbolic import N_COLORS, N_STATES, N_TYPES, MiniGridBatchEnv

    env = MiniGridBatchEnv("MiniGrid-Empty-5x5-v0", 2, 12)
    assert env.horizon == 12
    cells = 3 * 3
    assert env.obs_dim == cells * (N_TYPES + N_COLORS + N_STATES) + cells + 4 + N_TYPES + N_COLORS + 1
    o = env.reset([1, 2])
    k_pos = cells * (N_TYPES + N_COLORS + N_STATES)
    assert o[0, k_pos + 0] == 1.0 and o[0, k_pos + cells + 0] == 1.0  # agent at interior (0,0), facing east
    assert np.all(o[:, -1] == 1.0)
    plan = [2, 2, 1, 2, 2]  # forward, forward, turn right, forward, forward -> goal at step 5
    for t in range(12):
        a = np.array([plan[t] if t < len(plan) else 0, 0])
        o, r, te, tr, info = env.step(a)
        if t == 4:
            assert te.tolist() == [True, False] and r[0] > 0 and info["success"].tolist() == [True, False]
            assert not tr.any()
        if t == 11:
            assert tr.tolist() == [False, True] and not te[1]
        assert np.allclose(o[1, -1], (12 - (t + 1)) / 12)
    assert not env.active.any()
    # carried object is part of the observation (FullyObsWrapper alone drops it)
    from minigrid.core.world_object import Key

    env.reset([3, 4])
    env.envs[0].unwrapped.carrying = Key("yellow")
    env._encode(0)
    carry = env.obs()[0, -1 - (N_TYPES + N_COLORS):-1]
    assert carry.sum() == 2.0 and env.obs()[1, -1 - (N_TYPES + N_COLORS):-1].sum() == 0.0


def test_minigrid_doorkey_actor_is_small(base_plan):
    task = base_plan["tasks"]["minigrid_doorkey"]
    env = make_batch_env(task, 1)
    assert env.n_actions == 7 and env.horizon == task["horizon"]
    assert n_params(build_actor(task, env, 0)) < 200_000
